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
    Flask,
    request,
    jsonify,
    send_file,
    render_template,
    redirect,
    url_for,
    flash,
    make_response,
)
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
    jwt_required,
    get_jwt_identity,
    set_access_cookies,
    unset_jwt_cookies,
)
from werkzeug.security import generate_password_hash, check_password_hash
from celery import Celery
import requests

from config import Config
from models import db, User, Report
from analysis.xai import run_agnostic_xai_task

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# === App & Extension Setup ===
app = Flask(__name__)
app.config.from_object(Config)

OUTPUT_DIR = Path("reports")
OUTPUT_DIR.mkdir(exist_ok=True)
UPLOAD_FOLDER = Path("uploads")
UPLOAD_FOLDER.mkdir(exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
MODELS_FOLDER = Path("models")
MODELS_FOLDER.mkdir(exist_ok=True)
MODELS_META_FOLDER = MODELS_FOLDER / "meta"
MODELS_META_FOLDER.mkdir(exist_ok=True)

ALLOWED_MODEL_EXTENSIONS = {".pkl", ".h5"}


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
@celery.task
def xai_task(model_path, features, output_dir_str, report_id, bg_path, user_id):
    return run_agnostic_xai_task(
        model_path, features, output_dir_str, report_id, bg_path, user_id
    )


# === Helpers ===

def _is_safe_url(url: str):
    """
    Returns (True, None) or (False, reason).
    Rejects private/loopback addresses to prevent SSRF attacks.
    """
    try:
        parsed = urlparse(url)
    except Exception:
        return False, "Malformed URL"

    if parsed.scheme not in ("http", "https"):
        return False, "URL scheme must be http or https"

    hostname = parsed.hostname
    if not hostname:
        return False, "URL has no hostname"

    try:
        ip_str = socket.gethostbyname(hostname)
        addr = ipaddress.ip_address(ip_str)
        if addr.is_private or addr.is_loopback or addr.is_link_local or addr.is_reserved:
            return False, "URL resolves to a restricted internal address"
    except socket.gaierror:
        return False, f"Could not resolve hostname: {hostname}"

    return True, None


# === Routes ===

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
                "age": 35,
                "income": 52000,
                "credit_score": 720,
                "loan_amount": 15000,
                "employment_years": 8,
                "impactValue": 7.0,
                "likelihoodValue": 6.0,
            }
        },
        indent=2,
    )
    return render_template(
        "index.html", current_user=current_user, example_json=example_json
    )


@app.route("/api/v1/generate-report", methods=["POST"])
@jwt_required()
def generate_report():
    if get_jwt_identity() != str(current_user.id):
        return jsonify({"error": "Token mismatch"}), 403

    raw_json = request.form.get("json")
    if not raw_json:
        return jsonify({"error": "Missing 'json' field in form data"}), 400

    try:
        data = json.loads(raw_json)
        features = data.get("features", data)
    except json.JSONDecodeError as e:
        return jsonify({"error": f"Invalid JSON: {e}"}), 400

    if not isinstance(features, dict) or not features:
        return jsonify({"error": "'features' must be a non-empty JSON object"}), 400

    model_url = request.form.get("model_url")
    model_file = request.files.get("model_file")
    bg_file = request.files.get("bg_file")

    report_id = f"XAIR-{datetime.now().strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    model_path = None
    bg_path = None

    try:
        # --- Process Model Source ---
        if model_url and model_url.strip():
            safe, err = _is_safe_url(model_url)
            if not safe:
                return jsonify({"error": f"Invalid model URL: {err}"}), 400

            ext = os.path.splitext(urlparse(model_url).path)[1].lower() or ".pkl"
            if ext not in ALLOWED_MODEL_EXTENSIONS:
                return jsonify({"error": "Model URL must point to a .pkl or .h5 file"}), 400

            model_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}_download{ext}"
            # timeout=(connect_sec, read_sec) — allows large model downloads
            with requests.get(model_url, stream=True, timeout=(10, 120)) as r:
                r.raise_for_status()
                with open(model_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)

        elif model_file and model_file.filename != "":
            ext = os.path.splitext(secure_filename(model_file.filename))[1].lower()
            if ext not in ALLOWED_MODEL_EXTENSIONS:
                return jsonify({"error": "Model file must be .pkl or .h5"}), 400
            model_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}{ext}"
            model_file.save(model_path)

        else:
            return jsonify({"error": "A model file or URL is required"}), 400

        # --- Process Background CSV ---
        if bg_file and bg_file.filename != "":
            bg_path = UPLOAD_FOLDER / f"{uuid.uuid4().hex}_bg.csv"
            bg_file.save(bg_path)

        # --- Dispatch XAI Task ---
        # Synchronous path (no Redis broker): call directly so exceptions and
        # return values are never swallowed by Celery's eager-mode memory backend.
        if app.config.get("CELERY_TASK_ALWAYS_EAGER"):
            result = run_agnostic_xai_task(
                str(model_path),
                features,
                str(OUTPUT_DIR),
                report_id,
                str(bg_path) if bg_path else None,
                current_user.id,
            )
            return jsonify({
                "status": "success",
                "reportId": report_id,
                "reports": result,
            }), 200

        # Async path (Redis broker): enqueue and let frontend poll.
        task = xai_task.delay(
            str(model_path),
            features,
            str(OUTPUT_DIR),
            report_id,
            str(bg_path) if bg_path else None,
            current_user.id,
        )
        return jsonify({
            "status": "processing",
            "reportId": report_id,
            "taskId": task.id,
        }), 202

    except Exception as e:
        logger.exception("Report generation failed for %s", report_id)
        # Guard: clean up only if xai.py's finally block hasn't already done so
        if model_path and Path(model_path).exists():
            Path(model_path).unlink(missing_ok=True)
        if bg_path and Path(bg_path).exists():
            Path(bg_path).unlink(missing_ok=True)
        return jsonify({"error": str(e)}), 500


@app.route("/api/v1/task-status/<task_id>")
@jwt_required()
def task_status(task_id):
    task = xai_task.AsyncResult(task_id)
    if task.state == "SUCCESS":
        return jsonify({"status": "success", "reports": task.result})
    elif task.state == "FAILURE":
        return jsonify({"status": "error", "error": str(task.info)}), 500
    else:
        return jsonify({"status": "processing"})


@app.route("/reports/<path:filename>")
@jwt_required()
def serve_report(filename):
    safe_name = secure_filename(filename)
    if not safe_name:
        return "Invalid filename", 400

    file_path = (OUTPUT_DIR / safe_name).resolve()
    output_root = OUTPUT_DIR.resolve()

    # Canonicalization: reject any path that escapes the reports directory
    if not file_path.is_relative_to(output_root):
        return "Access denied", 403

    if not file_path.exists():
        return "File not found", 404

    return send_file(str(file_path), as_attachment=False)


@app.route("/model-library")
@login_required
def model_library():
    return render_template("model_library.html", current_user=current_user)


@app.route("/api/v1/model-library/upload", methods=["POST"])
@jwt_required()
def upload_model_to_library():
    if get_jwt_identity() != str(current_user.id):
        return jsonify({"error": "Token mismatch"}), 403

    model_name = request.form.get("model_name", "").strip()
    if not model_name:
        return jsonify({"error": "Model name is required"}), 400

    description = request.form.get("description", "").strip()
    model_file = request.files.get("model_file")

    if not model_file or model_file.filename == "":
        return jsonify({"error": "A model file is required"}), 400

    ext = os.path.splitext(secure_filename(model_file.filename))[1].lower()
    if ext not in ALLOWED_MODEL_EXTENSIONS:
        return jsonify({"error": "Model file must be .pkl or .h5"}), 400

    # Build filename from user-supplied name; sanitise to safe ASCII slug
    slug = re.sub(r"[^\w\s-]", "", model_name.lower())
    slug = re.sub(r"[\s-]+", "_", slug).strip("_") or uuid.uuid4().hex[:8]
    filename = f"{slug}{ext}"
    # Avoid overwriting an existing model with the same slug
    if (MODELS_FOLDER / filename).exists():
        filename = f"{slug}_{uuid.uuid4().hex[:6]}{ext}"

    model_file.save(MODELS_FOLDER / filename)

    meta = {
        "name": model_name,
        "description": description,
        "filename": filename,
        "uploaded_by": current_user.username,
        "uploaded_at": datetime.now().isoformat(),
    }
    meta_filename = filename.rsplit(".", 1)[0] + ".meta.json"
    with open(MODELS_META_FOLDER / meta_filename, "w") as f:
        json.dump(meta, f, indent=2)

    logger.info("Model '%s' saved as %s by user %s", model_name, filename, current_user.username)
    return jsonify({"status": "success", "model_name": model_name, "filename": filename}), 200


@app.route("/health")
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    app.run(host="0.0.0.0", port=5000, debug=debug)
