# app.py
import os
import re
import json
import uuid
import socket
import ipaddress
import logging
from urllib.parse import urlparse
from datetime import datetime
from pathlib import Path
from werkzeug.utils import secure_filename
from flask import (
    request,
    jsonify,
    send_file,
    render_template,
    redirect,
    url_for,
    flash,
    make_response,
)
from flask_openapi3 import OpenAPI, Info
from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate
from flask_login import (
    LoginManager,
    login_user,
    login_required,
    logout_user,
    current_user,
)
from flask_jwt_extended import (
    JWTManager,
    create_access_token,
    verify_jwt_in_request,
    get_jwt_identity,
    set_access_cookies,
    unset_jwt_cookies,
)
from werkzeug.security import generate_password_hash, check_password_hash
from celery import Celery
import hashlib
import requests

from config import Config
from models import db, User, Report
from analysis.xai import run_agnostic_xai_task
from analysis.model_inspector import inspect_model
from analysis.baseline_comparator import save_baseline
from analysis.url_safety import is_safe_url
from swagger_schemas import (
    tag_reports,
    tag_models,
    tag_system,
    GenerateReportForm,
    ModelUploadForm,
    TaskIdPath,
    ReportFilePath,
    GenerateReportResponse,
    TaskStatusResponse,
    ModelUploadResponse,
    ModelLibraryListResponse,
    ErrorResponse,
    HealthResponse,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# === App & Extension Setup ===
_info = Info(
    title="XAI Manager API",
    version="1.0.0",
    description=(
        "REST API for model-agnostic Explainable AI report generation. "
        "Supports SHAP, LIME, DiCE, Anchors, and Integrated Gradients. "
        "All `/api/v1/` endpoints require a valid JWT stored in the `access_token_cookie` cookie. "
        "Log in via `POST /login` (browser form) to obtain the cookie, then use the Swagger UI to test."
    ),
)

app = OpenAPI(
    __name__,
    info=_info,
    doc_prefix="/api/docs",
    swagger_url="/",
)
app.config.from_object(Config)
# Ensure Werkzeug picks up the limit even if flask-openapi3 defers config loading
app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH

OUTPUT_DIR = Path("reports")
OUTPUT_DIR.mkdir(exist_ok=True)
UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
MODELS_FOLDER = Path("models")
MODELS_FOLDER.mkdir(exist_ok=True)
MODELS_META_FOLDER = MODELS_FOLDER / "meta"
MODELS_META_FOLDER.mkdir(exist_ok=True)
MODELS_BASELINES_FOLDER = MODELS_FOLDER / "baselines"
MODELS_BASELINES_FOLDER.mkdir(exist_ok=True)
MODELS_CODE_VULN_DATA_FOLDER = MODELS_FOLDER / "code_vuln_data"
MODELS_CODE_VULN_DATA_FOLDER.mkdir(exist_ok=True)
MODELS_JAMMING_NORM_FOLDER = MODELS_FOLDER / "jamming_norm"
MODELS_JAMMING_NORM_FOLDER.mkdir(exist_ok=True)

ALLOWED_MODEL_EXTENSIONS = {".pkl", ".h5", ".onnx"}
ALLOWED_MODEL_KINDS = {"tabular", "code_vulnerability", "code_vulnerability_remote", "jamming_cnn"}
# Per-request data files for jamming_cnn models (resource grids)
ALLOWED_INPUT_EXTENSIONS = {".h5", ".npz"}


def _load_library_meta(ref: str) -> dict | None:
    """Reads models/meta/<ref>.meta.json, or None if it doesn't exist."""
    safe_ref = secure_filename(ref)
    meta_path = MODELS_META_FOLDER / f"{safe_ref}.meta.json"
    if not meta_path.exists():
        return None
    with open(meta_path, encoding="utf-8") as f:
        return json.load(f)


# === Celery Factory ===
def make_celery(flask_app):
    celery = Celery(flask_app.import_name, broker=flask_app.config["CELERY_BROKER_URL"])
    celery.conf.update(flask_app.config)

    class ContextTask(celery.Task):
        def __call__(self, *args, **kwargs):
            with flask_app.app_context():
                return self.run(*args, **kwargs)

    celery.Task = ContextTask
    return celery


celery = make_celery(app)

jwt = JWTManager(app)
db.init_app(app)
migrate = Migrate(app, db)
login_manager = LoginManager(app)
login_manager.login_view = "login"


@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))


# === Celery Task ===
# Implementation STEP 5.3
@celery.task
def xai_task(
    model_path, features, output_dir_str, report_id, bg_path, user_id,
    remote_config=None, cleanup=True, input_path=None, model_display_name=None
):
    return run_agnostic_xai_task(
        model_path, features, output_dir_str, report_id, bg_path, user_id,
        remote_config=remote_config, cleanup=cleanup, input_path=input_path, model_display_name=model_display_name
    )


# === Helpers ===


_is_safe_url = is_safe_url  # kept as a module-level name; logic now in analysis/url_safety.py


# === Protect API docs (login_required) ===


@app.before_request
def _protect_api_docs():
    if request.path.startswith("/api/docs"):
        if not current_user.is_authenticated:
            return redirect(url_for("login"))


# === UI Routes (HTML, no OpenAPI schema needed) ===


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            access_token = create_access_token(identity=str(user.id))
            resp = make_response(redirect(url_for("index")))
            set_access_cookies(resp, access_token)
            return resp
        flash("Invalid username or password", "danger")
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    resp = make_response(redirect(url_for("login")))
    unset_jwt_cookies(resp)
    return resp


@app.route("/")
@login_required
def index():
    example_json = json.dumps(
        {
            "features": {
                "Day_0": 0,
                "Day_1": 0,
                "Day_2": 0,
                "Day_3": 0,
                "Day_4": 0,
                "Day_7": 1,
                "Σκληρότητα": 218.9533333,
                "WI": 37.57,
                "L*": 87.15,
                "a*": 0.32,
                "b*": 29.44,
            }
        },
        indent=2,
        # Keep "Σκληρότητα" readable in the textarea instead of \u escapes.
        ensure_ascii=False,
    )
    return render_template(
        "index.html", current_user=current_user, example_json=example_json
    )


@app.route("/model-library")
@login_required
def model_library():
    return render_template("model_library.html", current_user=current_user)


_REPORT_ID_RE = re.compile(r"^XAIR-\d{8}-[0-9A-F]{6}")


# Serve report files — uses Flask path converter, kept as @app.route.
# Layout: reports/<report_id>/<file>. Old flat links (reports/<file>, from
# before reports got their own folders) are redirected to the new location.
@app.route("/reports/<path:filename>")
@login_required
def serve_report(filename):
    parts = filename.split("/")
    if len(parts) > 2:
        return "Invalid filename", 400
    safe_parts = [secure_filename(p) for p in parts]
    if not all(safe_parts) or safe_parts != parts:
        return "Invalid filename", 400

    output_root = OUTPUT_DIR.resolve()
    file_path = output_root.joinpath(*safe_parts).resolve()

    if not file_path.is_relative_to(output_root):
        return "Access denied", 403

    if not file_path.is_file():
        if len(safe_parts) == 1:
            m = _REPORT_ID_RE.match(safe_parts[0])
            if m and (output_root / m.group(0) / safe_parts[0]).is_file():
                return redirect(f"/reports/{m.group(0)}/{safe_parts[0]}", code=301)
        return "File not found", 404

    return send_file(str(file_path), as_attachment=False)


# === API Routes (OpenAPI-documented) ===


@app.post(
    "/api/v1/generate-report",
    tags=[tag_reports],
    responses={
        "200": GenerateReportResponse,
        "202": GenerateReportResponse,
        "400": ErrorResponse,
        "403": ErrorResponse,
        "500": ErrorResponse,
    },
    summary="Generate an XAI report",
    description=(
        "For tabular models (.pkl sklearn / .h5 Keras): runs SHAP, LIME, DiCE, Anchors, "
        "and Integrated Gradients on the supplied model and feature values. "
        "For code-vulnerability models (a raw CodeBERT embeddings matrix .pkl): pass "
        "`{\"code\": \"...\"}` instead of a flat feature dict, and use `bg_file` for the "
        "labeled reference CSV (or register one via the Model Library so it's reused "
        "automatically). For jamming CNN models (.onnx registered as kind 'jamming_cnn'): "
        "upload the resource grids as `input_file` (.h5 or .npz); `json` may be `{}` or "
        "`{\"explain_indices\": [0, 5], \"max_explain\": 6}` to choose drilldown samples. "
        "Returns download links for the JSON and PDF reports. "
        "When Celery is configured (Redis broker), the task is queued and a `taskId` is "
        "returned for polling via `GET /api/v1/task-status/{task_id}`."
    ),
)
def generate_report(form: GenerateReportForm):
    verify_jwt_in_request()
    if get_jwt_identity() != str(current_user.id):
        return jsonify({"error": "Token mismatch"}), 403

    raw_json = request.form.get("json")
    if not raw_json:
        return jsonify({"error": "Missing 'json' field in form data"}), 400

    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as e:
        return jsonify({"error": f"Invalid JSON: {e}"}), 400

    if not isinstance(data, dict):
        return (
            jsonify(
                {
                    "error": (
                        "The 'json' field must be a JSON object, not a "
                        f"{type(data).__name__}. Expected either "
                        '{"features": {...}} for tabular models, or '
                        '{"code": "..."} for code-vulnerability models '
                        "(not a list of records)."
                    )
                }
            ),
            400,
        )

    features = data.get("features", data)
    input_file = request.files.get("input_file")
    has_input_file = bool(input_file and input_file.filename)

    # jamming_cnn requests carry their data in input_file; the JSON then only
    # holds optional drilldown options and may legitimately be empty.
    if not isinstance(features, dict) or (not features and not has_input_file):
        return (
            jsonify(
                {
                    "error": (
                        "'features' must be a non-empty JSON object "
                        "(for Jamming Classifier models, upload the grids as input_file)"
                    )
                }
            ),
            400,
        )

    model_ref = request.form.get("model_ref")
    model_url = request.form.get("model_url")
    model_file = request.files.get("model_file")
    bg_file = request.files.get("bg_file")
    # Never persisted — read fresh from this request only, forwarded straight
    # into the task args and discarded once the report is generated.
    auth_header_value = request.form.get("auth_header_value") or None

    report_id = (
        f"XAIR-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    )
    model_path = None
    bg_path = None
    input_path = None
    remote_config = None
    model_display_name = None  # Store the original model name. (Implementation STEP 5)
    # False only when model_path is pointed directly at a permanent Model
    # Library file (via model_ref) rather than a throwaway per-request upload.
    cleanup = True

    try:
        # --- Process Model Source ---
        if model_ref and model_ref.strip():
            meta = _load_library_meta(model_ref.strip())
            if not meta:
                return jsonify({"error": f"No registered model found for ref '{model_ref}'"}), 400

            model_display_name = meta.get("name") # Implementation STEP 5.1
            kind = meta.get("kind", "tabular")
            if kind == "code_vulnerability_remote":
                endpoint_url = meta.get("endpoint_url")
                safe, err = _is_safe_url(endpoint_url)
                if not safe:
                    return jsonify({"error": f"Registered endpoint URL is unsafe: {err}"}), 400
                remote_config = {
                    "endpoint_url": endpoint_url,
                    "auth_header_name": meta.get("auth_header_name"),
                    "auth_header_value": auth_header_value,
                }
            else:
                filename = meta.get("filename")
                candidate = MODELS_FOLDER / filename if filename else None
                if not candidate or not candidate.exists():
                    return (
                        jsonify({"error": f"Registered model file for '{model_ref}' is missing on disk"}),
                        400,
                    )
                model_path = candidate
                cleanup = False  # permanent library file — never delete it

        elif model_url and model_url.strip():
            model_display_name = model_url # (Implementation STEP 5.1)
            safe, err = _is_safe_url(model_url)
            if not safe:
                return jsonify({"error": f"Invalid model URL: {err}"}), 400

            ext = os.path.splitext(urlparse(model_url).path)[1].lower() or ".pkl"
            if ext not in ALLOWED_MODEL_EXTENSIONS:
                return (
                    jsonify({"error": "Model URL must point to a .pkl, .h5 or .onnx file"}),
                    400,
                )

            model_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}_download{ext}"
            with requests.get(model_url, stream=True, timeout=(10, 120)) as r:
                r.raise_for_status()
                with open(model_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)

        elif model_file and model_file.filename != "":
            model_display_name = model_file.filename # Implementation STEP 5.1
            ext = os.path.splitext(secure_filename(model_file.filename))[1].lower()
            if ext not in ALLOWED_MODEL_EXTENSIONS:
                return jsonify({"error": "Model file must be .pkl, .h5 or .onnx"}), 400
            model_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}{ext}"
            model_file.save(model_path)

        else:
            return (
                jsonify({"error": "A model file, model URL, or registered model_ref is required"}),
                400,
            )

        # --- Process Background CSV ---
        if bg_file and bg_file.filename != "":
            bg_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}_bg.csv"
            bg_file.save(bg_path)

        # --- Process Input Data File (jamming_cnn grids) ---
        if has_input_file:
            in_ext = os.path.splitext(secure_filename(input_file.filename))[1].lower()
            if in_ext not in ALLOWED_INPUT_EXTENSIONS:
                return jsonify({"error": "input_file must be .h5 or .npz"}), 400
            input_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}_input{in_ext}"
            input_file.save(input_path)

        # --- Dispatch XAI Task ---
        if app.config.get("CELERY_TASK_ALWAYS_EAGER"):
            result = run_agnostic_xai_task(
                str(model_path) if model_path else None,
                features,
                str(OUTPUT_DIR),
                report_id,
                str(bg_path) if bg_path else None,
                current_user.id,
                remote_config=remote_config,
                cleanup=cleanup,
                input_path=str(input_path) if input_path else None,
                model_display_name=model_display_name, # Implementation Step 5.2
            )
            return (
                jsonify(
                    {"status": "success", "reportId": report_id, "reports": result}
                ),
                200,
            )

        task = xai_task.delay(
            str(model_path) if model_path else None,
            features,
            str(OUTPUT_DIR),
            report_id,
            str(bg_path) if bg_path else None,
            current_user.id,
            remote_config,
            cleanup,
            str(input_path) if input_path else None,
            model_display_name=model_display_name,  # Implementation Step 5.2
        )
        return (
            jsonify({"status": "processing", "reportId": report_id, "taskId": task.id}),
            202,
        )

    except Exception as e:
        logger.exception("Report generation failed for %s", report_id)
        if cleanup and model_path and Path(model_path).exists():
            Path(model_path).unlink(missing_ok=True)
        if bg_path and Path(bg_path).exists():
            Path(bg_path).unlink(missing_ok=True)
        if input_path and Path(input_path).exists():
            Path(input_path).unlink(missing_ok=True)
        return jsonify({"error": str(e)}), 500


@app.get(
    "/api/v1/task-status/<task_id>",
    tags=[tag_reports],
    responses={
        "200": TaskStatusResponse,
        "500": ErrorResponse,
    },
    summary="Poll async task status",
    description="Returns the current state of a Celery XAI task. Poll until status is 'success' or 'error'.",
)
def task_status(path: TaskIdPath):
    verify_jwt_in_request()
    task = xai_task.AsyncResult(path.task_id)
    if task.state == "SUCCESS":
        return jsonify({"status": "success", "reports": task.result})
    elif task.state == "FAILURE":
        return jsonify({"status": "error", "error": str(task.info)}), 500
    else:
        return jsonify({"status": "processing"})


@app.post(
    "/api/v1/model-library/upload",
    tags=[tag_models],
    responses={
        "200": ModelUploadResponse,
        "400": ErrorResponse,
        "403": ErrorResponse,
    },
    summary="Upload a model to the library",
    description=(
        "Saves a trained model (.pkl, .h5, or .onnx for model_kind='jamming_cnn' together "
        "with its normalisation .npz as `norm_file`) to the `models/` directory under a filename "
        "derived from the user-supplied name. A JSON sidecar with metadata is written to `models/meta/`."
    ),
)
def upload_model_to_library(form: ModelUploadForm):
    verify_jwt_in_request()
    if get_jwt_identity() != str(current_user.id):
        return jsonify({"error": "Token mismatch"}), 403

    model_name = request.form.get("model_name", "").strip()
    if not model_name:
        return jsonify({"error": "Model name is required"}), 400

    description = request.form.get("description", "").strip()
    model_file = request.files.get("model_file")

    model_kind = request.form.get("model_kind", "tabular").strip().lower() or "tabular"
    if model_kind not in ALLOWED_MODEL_KINDS:
        return (
            jsonify({"error": f"model_kind must be one of {sorted(ALLOWED_MODEL_KINDS)}"}),
            400,
        )

    slug = re.sub(r"[^\w\s-]", "", model_name.lower())
    slug = re.sub(r"[\s-]+", "_", slug).strip("_") or uuid.uuid4().hex[:8]

    # --- code_vulnerability_remote: no file at all, just an endpoint contract ---
    if model_kind == "code_vulnerability_remote":
        endpoint_url = request.form.get("endpoint_url", "").strip()
        if not endpoint_url:
            return jsonify({"error": "endpoint_url is required for code_vulnerability_remote models"}), 400
        safe, err = _is_safe_url(endpoint_url)
        if not safe:
            return jsonify({"error": f"Invalid endpoint_url: {err}"}), 400

        # Only the header NAME is persisted (e.g. "Authorization") — never a
        # secret value. The actual credential is supplied fresh per report
        # request and never written to disk.
        auth_header_name = request.form.get("auth_header_name", "").strip() or None

        if (MODELS_META_FOLDER / f"{slug}.meta.json").exists():
            slug = f"{slug}_{uuid.uuid4().hex[:6]}"

        meta = {
            "name": model_name,
            "description": description,
            "filename": None,
            "kind": model_kind,
            "endpoint_url": endpoint_url,
            "auth_header_name": auth_header_name,
            "uploaded_by": current_user.username,
            "uploaded_at": datetime.now().isoformat(),
        }
        with open(MODELS_META_FOLDER / f"{slug}.meta.json", "w") as f:
            json.dump(meta, f, indent=2)

        logger.info(
            "Remote model '%s' registered (ref=%s, endpoint=%s) by user %s",
            model_name, slug, endpoint_url, current_user.username,
        )
        return (
            jsonify(
                {
                    "status": "success",
                    "model_name": model_name,
                    "ref": slug,
                    "kind": model_kind,
                    "inspection": {"model_type": "Remote endpoint (no local inspection)"},
                }
            ),
            200,
        )

    if not model_file or model_file.filename == "":
        return jsonify({"error": "A model file is required"}), 400

    ext = os.path.splitext(secure_filename(model_file.filename))[1].lower()
    if ext not in ALLOWED_MODEL_EXTENSIONS:
        return jsonify({"error": "Model file must be .pkl, .h5 or .onnx"}), 400
    if (ext == ".onnx") != (model_kind == "jamming_cnn"):
        return (
            jsonify({"error": "ONNX files are only supported as model_kind 'jamming_cnn', and vice versa"}),
            400,
        )

    # jamming_cnn models need their training normalisation stats + class names.
    norm_file = None
    if model_kind == "jamming_cnn":
        norm_file = request.files.get("norm_file")
        if not norm_file or norm_file.filename == "":
            return (
                jsonify({"error": "A norm_file (.npz with normalisation stats and class_names) is required for jamming_cnn models"}),
                400,
            )
        if os.path.splitext(secure_filename(norm_file.filename))[1].lower() != ".npz":
            return jsonify({"error": "norm_file must be a .npz file"}), 400

    # code_vulnerability models are a raw embeddings matrix with no labels of
    # their own, so a labeled reference CSV (code + CVE/CWE/CVSS columns) must
    # be uploaded alongside it to build the nearest-neighbor database.
    reference_csv_file = None
    if model_kind == "code_vulnerability":
        reference_csv_file = request.files.get("reference_csv")
        if not reference_csv_file or reference_csv_file.filename == "":
            return (
                jsonify(
                    {
                        "error": (
                            "A reference_csv file is required for code_vulnerability "
                            "models (labeled code samples with CVE/CWE/CVSS columns, "
                            "including a METHOD_CHANGE_code column)."
                        )
                    }
                ),
                400,
            )
        ref_ext = os.path.splitext(secure_filename(reference_csv_file.filename))[1].lower()
        if ref_ext != ".csv":
            return jsonify({"error": "reference_csv must be a .csv file"}), 400

    filename = f"{slug}{ext}"
    if (MODELS_FOLDER / filename).exists():
        filename = f"{slug}_{uuid.uuid4().hex[:6]}{ext}"
        slug = filename.rsplit(".", 1)[0]

    model_file.save(MODELS_FOLDER / filename)

    reference_csv_filename = None
    if reference_csv_file is not None:
        reference_csv_filename = f"{slug}.csv"
        reference_csv_file.save(MODELS_CODE_VULN_DATA_FOLDER / reference_csv_filename)

    norm_filename = None
    if norm_file is not None:
        norm_filename = f"{slug}.npz"
        norm_file.save(MODELS_JAMMING_NORM_FOLDER / norm_filename)
        # Reject an incompatible pair up front rather than at the first report.
        try:
            from analysis.jamming.model import OnnxJammingModel
            from analysis.jamming.preprocessing import load_norm

            load_norm(str(MODELS_JAMMING_NORM_FOLDER / norm_filename))
            OnnxJammingModel(str(MODELS_FOLDER / filename))
        except Exception as e:
            (MODELS_FOLDER / filename).unlink(missing_ok=True)
            (MODELS_JAMMING_NORM_FOLDER / norm_filename).unlink(missing_ok=True)
            return jsonify({"error": f"Invalid jamming_cnn model/norm pair: {e}"}), 400

    sha256 = hashlib.sha256((MODELS_FOLDER / filename).read_bytes()).hexdigest()
    inspection = inspect_model(
        str(MODELS_FOLDER / filename),
        norm_path=str(MODELS_JAMMING_NORM_FOLDER / norm_filename) if norm_filename else None,
    )

    meta = {
        "name": model_name,
        "description": description,
        "filename": filename,
        "kind": model_kind,
        "reference_csv": reference_csv_filename,
        "norm_file": norm_filename,
        "uploaded_by": current_user.username,
        "uploaded_at": datetime.now().isoformat(),
        "sha256": sha256,
        "inspection": inspection,
    }
    meta_filename = filename.rsplit(".", 1)[0] + ".meta.json"
    with open(MODELS_META_FOLDER / meta_filename, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(
        "Model '%s' saved as %s (kind=%s) by user %s",
        model_name, filename, model_kind, current_user.username,
    )
    return (
        jsonify(
            {
                "status": "success",
                "model_name": model_name,
                "filename": filename,
                "ref": slug,
                "kind": model_kind,
                "inspection": inspection,
            }
        ),
        200,
    )


@app.get(
    "/api/v1/model-library",
    tags=[tag_models],
    responses={"200": ModelLibraryListResponse},
    summary="List registered models",
    description=(
        "Lists every model registered in the Model Library (ref, name, kind, description). "
        "`ref` is what POST /api/v1/generate-report accepts as `model_ref` to reuse this "
        "model without re-uploading a file — required for code_vulnerability_remote models, "
        "since they have no file to re-upload in the first place."
    ),
)
def list_library_models():
    verify_jwt_in_request()
    entries = []
    for meta_path in sorted(MODELS_META_FOLDER.glob("*.meta.json")):
        try:
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
        except Exception:
            continue
        entries.append(
            {
                "ref": meta_path.stem.removesuffix(".meta"),
                "name": meta.get("name"),
                "kind": meta.get("kind", "tabular"),
                "description": meta.get("description", ""),
                "auth_header_name": meta.get("auth_header_name"),
            }
        )
    return jsonify({"models": entries}), 200


@app.post(
    "/api/v1/model-library/<filename>/baseline",
    tags=[tag_models],
    responses={
        "200": ModelUploadResponse,
        "400": ErrorResponse,
        "403": ErrorResponse,
        "404": ErrorResponse,
    },
    summary="Save baseline samples for a library model",
    description=(
        "Stores one representative JSON sample per predicted class. "
        "These baselines are used at inference time to compute an anomaly score "
        "that detects malformed or out-of-distribution inputs."
    ),
)
def save_model_baseline(path: ReportFilePath):
    verify_jwt_in_request()
    if get_jwt_identity() != str(current_user.id):
        return jsonify({"error": "Token mismatch"}), 403

    filename = path.filename
    meta_name = filename.rsplit(".", 1)[0] + ".meta.json"
    meta_path = MODELS_META_FOLDER / meta_name
    if not meta_path.exists():
        return jsonify({"error": f"No library model found for '{filename}'"}), 404

    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)

    body = request.get_json(silent=True) or {}
    samples = body.get("samples")
    if not samples or not isinstance(samples, dict):
        return (
            jsonify({"error": "'samples' must be a JSON object keyed by class label"}),
            400,
        )

    expected_classes = meta.get("inspection", {}).get("classes")
    if expected_classes is not None:
        expected_keys = {str(c) for c in expected_classes}
        provided_keys = set(samples.keys())
        missing = expected_keys - provided_keys
        if missing:
            return (
                jsonify({"error": f"Missing baseline for classes: {sorted(missing)}"}),
                400,
            )

    slug = filename.rsplit(".", 1)[0]
    save_baseline(slug, samples)

    logger.info(
        "Baseline saved for model '%s' by user %s", filename, current_user.username
    )
    return (
        jsonify(
            {
                "status": "success",
                "filename": filename,
                "classes": sorted(samples.keys()),
            }
        ),
        200,
    )


@app.route("/assets/<path:filename>")
def serve_asset(filename):
    return send_file(f"assets/{filename}")


@app.get(
    "/health",
    tags=[tag_system],
    responses={"200": HealthResponse},
    summary="Health check",
    description="Returns 200 OK when the server is running. No authentication required.",
)
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=5000, debug=debug)
