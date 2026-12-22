# analysis/xai.py
import os
import json
import shutil
import hashlib
import logging
import joblib
import numpy as np
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)

import matplotlib

matplotlib.use("Agg")
import warnings

warnings.filterwarnings("ignore", message="X does not have valid feature names")

# Local imports
from models import db, Report
from .data_utils import load_and_encode_data
from .report_generation import (
    generate_pdf_report,
    generate_code_vuln_pdf_report,
    generate_jamming_pdf_report,
)
from .risk_assessment import calculate_risk_and_class
from .baseline_comparator import compare_to_baseline
from .llm_advisor import suggest_algorithms, analyze_anomaly, analyze_pdp, analyze_code_vulnerability
from .code_vuln.reference_store import build_or_load_reference
from .code_vuln.predictor import predict as predict_code_vulnerability
from .code_vuln.remote_predictor import predict_remote
from .jamming.pipeline import run_jamming_analysis
from analysis.features_to_attack import (
    build_jamming_features_to_attack,
    build_tabular_features_to_attack,
)
from .captions import build_tabular_captions
from .url_safety import is_safe_url
from .xai_algos.shap_exp import ShapExplainer
from .xai_algos.lime_exp import LimeExplainer
from .xai_algos.dice_exp import DiceExplainer
from .xai_algos.anchors_exp import AnchorsExplainer
from .xai_algos.ig_exp import IntegratedGradientsExplainer
from .xai_algos.pdp_exp import PDPExplainer


_MODELS_META_FOLDER = Path("models") / "meta"
_MODELS_BASELINES_FOLDER = Path("models") / "baselines"
_MODELS_CODE_VULN_DATA_FOLDER = Path("models") / "code_vuln_data"
_MODELS_CODE_VULN_CACHE_FOLDER = Path("models") / "code_vuln_cache"
_MODELS_JAMMING_NORM_FOLDER = Path("models") / "jamming_norm"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_meta_by_hash(sha256_hex: str) -> dict | None:
    """Scan models/meta/*.meta.json for a matching sha256 field."""
    for meta_file in _MODELS_META_FOLDER.glob("*.meta.json"):
        try:
            with open(meta_file, encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("sha256") == sha256_hex:
                return meta
        except Exception:
            continue
    return None


_EXPLAINER_ALGO_NAME = {
    "ShapExplainer": "SHAP",
    "LimeExplainer": "LIME",
    "DiceExplainer": "DiCE",
    "AnchorsExplainer": "Anchors",
    "IntegratedGradientsExplainer": "IntegratedGradients",
}


def _extract_lime_feature(condition: str, feature_names: list[str]) -> str:
    """Recover the underlying feature name from a LIME condition string.

    LIME conditions come in different shapes depending on whether the split is
    one-sided ("Feature > value") or a binned range ("value < Feature <= value"),
    so the feature name isn't reliably the first whitespace token. Match against
    the known feature list instead, preferring the longest match to avoid a
    shorter name matching as a substring of a longer one.
    """
    matches = [f for f in feature_names if f in condition]
    if matches:
        return max(matches, key=len)
    return condition.split(" ")[0]


def _consistency_check(
    shap_weights: dict, lime_weights: dict, feature_names: list[str], top_n: int = 5
) -> dict:
    """Compare top-N features from SHAP vs LIME and return an overlap/disagreement report."""
    shap_top = sorted(shap_weights, key=lambda k: abs(shap_weights[k]), reverse=True)[:top_n]
    lime_features = {}
    for condition, w in lime_weights.items():
        feat = _extract_lime_feature(condition, feature_names)
        if feat not in lime_features or abs(w) > abs(lime_features[feat]):
            lime_features[feat] = w
    lime_top = sorted(lime_features, key=lambda k: abs(lime_features[k]), reverse=True)[:top_n]
    overlap = len(set(shap_top) & set(lime_top))
    return {
        "consistency_score": round(overlap / top_n, 2),
        "shap_top": shap_top,
        "lime_top": lime_top,
        "disagreements": [f for f in shap_top if f not in set(lime_top)],
    }


def _expected_feature_order(model) -> list[str] | None:
    """The column order the model was fitted with, if it stored feature names."""
    try:
        from sklearn.pipeline import Pipeline
        candidate = model.steps[0][1] if isinstance(model, Pipeline) else model
    except ImportError:
        candidate = model
    names = getattr(candidate, "feature_names_in_", None)
    return [str(n) for n in names] if names is not None else None


def _align_to_model_order(data_context: dict, order: list[str]) -> None:
    """
    Reorder every input/background frame to the model's own column order.
    Models receive plain arrays (by position), so a JSON with the right names
    in a different order would otherwise feed values into the wrong inputs.
    """
    if data_context["feature_names"] == order:
        return
    for key in ("encoded_input_df", "encoded_bg_df", "original_bg_df"):
        data_context[key] = data_context[key][order]
    data_context["feature_names"] = list(order)


def _check_feature_compatibility(model, feature_names: list[str]):
    """Raise a descriptive ValueError when the model's expected features don't match input."""
    # Unwrap Pipeline so we check the first transformer's expectations
    try:
        from sklearn.pipeline import Pipeline
        candidate = model.steps[0][1] if isinstance(model, Pipeline) else model
    except ImportError:
        candidate = model

    expected_names = getattr(candidate, "feature_names_in_", None)
    expected_count = getattr(candidate, "n_features_in_", None)

    if expected_names is not None:
        expected = list(expected_names)
        provided = set(feature_names)
        missing = [f for f in expected if f not in provided]
        extra   = [f for f in feature_names if f not in set(expected)]
        if missing or extra:
            lines = [
                f"Feature mismatch: model expects {len(expected)} features, got {len(feature_names)}."
            ]
            if missing:
                lines.append(f"  Missing ({len(missing)}): {', '.join(missing)}")
            if extra:
                lines.append(f"  Unexpected ({len(extra)}): {', '.join(extra)}")
            raise ValueError("\n".join(lines))
    elif expected_count is not None and expected_count != len(feature_names):
        raise ValueError(
            f"Feature count mismatch: model expects {expected_count} features, "
            f"but {len(feature_names)} were provided. "
            "The model was not trained with named features, so exact names cannot be shown."
        )


def _run_code_vuln_task(model_path, features, output_dir, report_id, bg_path, user_id):
    """
    Prediction pipeline for code-vulnerability models (a raw CodeBERT
    embeddings matrix, not a real estimator). Input is source code text
    rather than a flat feature vector; the model's "explanation" is the
    nearest-neighbor evidence itself, so SHAP/LIME/etc. do not apply here.
    """
    code = features.get("code")
    if not code or not isinstance(code, str):
        raise ValueError(
            "Code-vulnerability models require a 'code' string field "
            '(e.g. {"code": "def foo(): ..."}), not a flat feature dict.'
        )

    # --- Resolve the labeled reference CSV ---
    # Priority: an uploaded bg_file for this request; otherwise, the CSV
    # registered against this exact model in the Model Library.
    reference_csv_path = bg_path
    model_hash = None
    try:
        model_hash = _sha256_file(model_path)
    except Exception:
        pass

    meta = _find_meta_by_hash(model_hash) if model_hash else None
    if not reference_csv_path and meta and meta.get("reference_csv"):
        candidate = _MODELS_CODE_VULN_DATA_FOLDER / meta["reference_csv"]
        if candidate.exists():
            reference_csv_path = str(candidate)

    if not reference_csv_path:
        raise ValueError(
            "No reference CSV available for this code-vulnerability model. "
            "Upload one as the background CSV for this request, or register "
            "it once via the Model Library (kind='code_vulnerability')."
        )

    # Cache slug: hash the reference CSV's own contents so identical CSVs
    # reuse the embedding cache regardless of upload path / report ID.
    ref_slug = _sha256_file(reference_csv_path)[:16]
    reference = build_or_load_reference(
        reference_csv_path, str(_MODELS_CODE_VULN_CACHE_FOLDER), ref_slug
    )

    prediction = predict_code_vulnerability(code, reference)
    return _finalize_code_vuln_report(
        code, prediction, output_dir, report_id, user_id, model_kind="code_vulnerability"
    )


def _run_remote_code_vuln_task(remote_config, features, output_dir, report_id, user_id):
    """
    Prediction pipeline for a code-vulnerability model hosted as a live HTTP
    endpoint instead of a local embeddings matrix. Same input contract and
    report shape as _run_code_vuln_task — only how the prediction itself is
    obtained differs.
    """
    code = features.get("code")
    if not code or not isinstance(code, str):
        raise ValueError(
            "Code-vulnerability models require a 'code' string field "
            '(e.g. {"code": "def foo(): ..."}), not a flat feature dict.'
        )

    endpoint_url = remote_config["endpoint_url"]
    # Re-validate right before the call, not just at Model Library registration
    # time — DNS can change in between, and this is an outbound call carrying
    # the user's source code to a third-party host.
    safe, reason = is_safe_url(endpoint_url)
    if not safe:
        raise ValueError(f"Registered endpoint URL is no longer safe to call: {reason}")

    prediction = predict_remote(
        code,
        endpoint_url,
        auth_header_name=remote_config.get("auth_header_name"),
        auth_header_value=remote_config.get("auth_header_value"),
    )
    return _finalize_code_vuln_report(
        code, prediction, output_dir, report_id, user_id, model_kind="code_vulnerability_remote"
    )


def _finalize_code_vuln_report(code, prediction, output_dir, report_id, user_id, model_kind):
    """
    Shared tail end of both code-vulnerability pipelines (local CodeBERT k-NN
    and remote endpoint): narrative, PDF/JSON report files, and the Report
    DB row. `prediction` must already be normalized to the shape produced by
    code_vuln.predictor.predict() / code_vuln.remote_predictor.predict_remote().
    """
    try:
        narrative = analyze_code_vulnerability(code, prediction)
    except Exception:
        logger.warning(
            "LLM code-vulnerability narrative failed for report %s.", report_id, exc_info=True,
        )
        narrative = None
    if not narrative:
        top = prediction["neighbors"][0] if prediction["neighbors"] else None
        narrative = (
            f"Predicted base severity: {prediction['predicted_base_severity']} "
            f"(score {prediction['severity_score']['average']}/10"
        )
        if prediction.get("reference_set_size") is not None:
            narrative += (
                f", based on the {prediction['k']} most similar historical fixes "
                f"out of {prediction['reference_set_size']} in the reference set)."
            )
        else:
            narrative += f", based on the {prediction['k']} most similar historical fixes)."
        if top:
            narrative += (
                f" Closest match: {top['cve_id']} ({top['cwe_id']}: {top['cwe_name']}), "
                f"similarity {top['similarity']:.3f}."
            )

    json_filename = f"{report_id}.json"
    pdf_filename = f"{report_id}.pdf"
    json_path = output_dir / json_filename
    pdf_path = output_dir / pdf_filename

    report_payload = {
        "reportId": report_id,
        "model_kind": model_kind,
        "input_code": code,
        "prediction": prediction,
        "narrative": narrative,
        "Features_to_attack": None # Code vulnerability models do not provide numerical feature importance scores.
    }

    generate_code_vuln_pdf_report(report_payload, pdf_path)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2, ensure_ascii=False)

    total_risk = None
    if prediction["severity_score"]["average"] is not None:
        total_risk = round(prediction["severity_score"]["average"] * 10, 1)

    top_neighbor = prediction["neighbors"][0] if prediction["neighbors"] else {}

    try:
        db_report = Report(
            id=report_id,
            kind=model_kind,
            total_risk=total_risk,
            risk_class=prediction["predicted_base_severity"],
            cve_id=top_neighbor.get("cve_id"),
            cwe_id=top_neighbor.get("cwe_id"),
            user_id=user_id,
            json_path=f"{report_id}/{json_filename}",
            pdf_path=f"{report_id}/{pdf_filename}",
        )
        db.session.add(db_report)
        db.session.commit()
    except Exception:
        db.session.rollback()
        raise

    return {
        "json": f"/reports/{report_id}/{json_filename}",
        "pdf": f"/reports/{report_id}/{pdf_filename}",
    }


def _run_jamming_task(model_path, features, output_dir, report_id, input_path, user_id):
    """
    Batch pipeline for the jamming CNN (ONNX, multi-input). Input is a grid
    file (.h5 / .npz) rather than a feature dict; `features` only carries
    optional drilldown options ({"explain_indices": [...], "max_explain": n}).
    The paired normalisation .npz is resolved from the Model Library entry
    whose sha256 matches this model file.
    """
    if not input_path:
        raise ValueError(
            "Jamming CNN models require an input grid file (.h5 or .npz) "
            "uploaded as 'input_file'."
        )

    meta = _find_meta_by_hash(_sha256_file(model_path))
    if not meta or meta.get("kind") != "jamming_cnn" or not meta.get("norm_file"):
        raise ValueError(
            "This ONNX model is not registered in the Model Library as a "
            "'jamming_cnn' model with its normalisation .npz. Register it once "
            "via the Model Library, then select it (or re-upload the same file)."
        )
    norm_path = _MODELS_JAMMING_NORM_FOLDER / meta["norm_file"]
    if not norm_path.exists():
        raise ValueError(f"Registered normalisation file '{meta['norm_file']}' is missing on disk")

    analysis = run_jamming_analysis(
        model_path, str(norm_path), input_path, features, output_dir, report_id
    )

    # PDF engine wants bare filenames (it resolves them in output_dir);
    # the JSON client wants reports/<report_id>/-prefixed URLs.
    pdf_plots = {k: Path(v).name for k, v in analysis["plots"].items()}
    json_plots = {k: f"reports/{report_id}/{Path(v).name}" for k, v in analysis["plots"].items()}
    for sample in analysis["samples"]:
        sample["plots"] = {k: Path(v).name for k, v in sample["plots"].items()}

    json_filename = f"{report_id}.json"
    pdf_filename = f"{report_id}.pdf"

    generate_jamming_pdf_report(
        {
            "reportId": report_id,
            "model_name": meta.get("name"),
            "analysis": analysis,
            "plots": pdf_plots,
            "captions": analysis["captions"],
            "narrative": analysis["narrative"],
        },
        output_dir / pdf_filename,
    )

    json_samples = [
        {**s, "plots": {k: f"reports/{report_id}/{v}" for k, v in s["plots"].items()}}
        for s in analysis["samples"]
    ]
    report_payload = {
        "reportId": report_id,
        "model_kind": "jamming_cnn",
        "model_name": meta.get("name"),
        "class_names": analysis["class_names"],
        "source_format": analysis["source_format"],
        "metrics": analysis["metrics"],
        "global_shap": analysis["global_shap"],
        "Features_to_attack": build_jamming_features_to_attack(meta.get("name"), analysis["global_shap"]),
        "shap_background": analysis["shap_background"],
        "samples": json_samples,
        "plots": json_plots,
        "plot_captions": analysis["captions"],
        "xai_rationale": {"narrative": analysis["narrative"]},
    }
    with open(output_dir / json_filename, "w", encoding="utf-8") as f:
        json.dump(report_payload, f, indent=2, ensure_ascii=False)

    # DB summary: risk_class = most frequent predicted class; total_risk = % of
    # grids predicted as any jamming class (if a "without/no jamming" class exists).
    dist = analysis["metrics"]["predicted_distribution"]
    dominant = max(dist, key=dist.get)
    benign = next(
        (c for c in analysis["class_names"] if c.lower().startswith(("without", "no "))), None
    )
    n = analysis["metrics"]["n_samples"]
    total_risk = round(100.0 * (n - dist[benign]) / n, 1) if benign and n else None

    try:
        db_report = Report(
            id=report_id,
            kind="jamming_cnn",
            total_risk=total_risk,
            risk_class=dominant[:20],
            user_id=user_id,
            json_path=f"{report_id}/{json_filename}",
            pdf_path=f"{report_id}/{pdf_filename}",
        )
        db.session.add(db_report)
        db.session.commit()
    except Exception:
        db.session.rollback()
        raise

    return {
        "json": f"/reports/{report_id}/{json_filename}",
        "pdf": f"/reports/{report_id}/{pdf_filename}",
    }

def run_agnostic_xai_task(
    model_path, features, output_dir_str, report_id, bg_path, user_id,
    remote_config=None, cleanup=True, input_path=None, model_display_name=None
):
    """
    Every report is written to its own folder, <output_dir_str>/<report_id>/,
    holding the JSON, the PDF and all plots. If generation fails, that folder
    is removed so no half-finished report is left behind.

    `model_display_name` preserves the original model filename or URL
    for models that are not registered in the Model Library.
    """
    report_dir = Path(output_dir_str) / report_id
    report_dir.mkdir(parents=True, exist_ok=True)
    try:
        return _run_xai_pipeline(
            model_path, features, report_dir, report_id, bg_path, user_id,
            remote_config=remote_config, cleanup=cleanup, input_path=input_path, model_display_name=model_display_name
        )
    except Exception:
        shutil.rmtree(report_dir, ignore_errors=True)
        raise

def _run_xai_pipeline(
    model_path, features, output_dir, report_id, bg_path, user_id,
    remote_config=None, cleanup=True, input_path=None, model_display_name=None
):
    """
    `output_dir` is this report's own folder (reports/<report_id>/).

    `input_path` is a per-request data file (.h5/.npz grids) used only by
    jamming_cnn (ONNX) models; it is always deleted afterward.

    `cleanup` controls whether model_path/bg_path get deleted afterward.
    Default True matches the original behavior for per-request uploads
    (throwaway files under uploads/). Callers resolving a *registered*
    Model Library entry directly (model_path pointing at models/<file>
    instead of a fresh upload) MUST pass cleanup=False — otherwise the
    permanent library file gets deleted after its first use.

    `model_display_name` preserves the original model filename or URL
    for models that are not registered in the Model Library.
    """
    is_nn = False
    is_classifier = False

    # A remote-endpoint model has no local file at all — model_path is None
    # and remote_config carries the endpoint URL/auth instead. Branch before
    # any file-loading logic runs.
    if remote_config is not None:
        return _run_remote_code_vuln_task(remote_config, features, output_dir, report_id, user_id)

    try:
        # --- STEP 1: Load Model ---
        ext = Path(model_path).suffix.lower()
        if ext == ".onnx":
            return _run_jamming_task(
                model_path, features, output_dir, report_id, input_path, user_id
            )
        if ext == ".h5":
            from tensorflow.keras.models import load_model

            model = load_model(model_path)
            is_nn = is_classifier = True
        else:
            model = joblib.load(model_path)
            is_classifier = hasattr(model, "predict_proba")

        # A raw embeddings matrix (no .predict) means this is a code-vulnerability
        # k-NN model, not a tabular estimator — route to its own pipeline entirely.
        if isinstance(model, np.ndarray):
            return _run_code_vuln_task(
                model_path, features, output_dir, report_id, bg_path, user_id
            )

        # --- STEP 2: Prepare Data ---
        # Strip keys that are metadata/targets, not model input features
        _NON_FEATURES = {"Label", "label", "impactValue", "likelihoodValue"}
        features = {k: v for k, v in features.items() if k not in _NON_FEATURES}

        data_context = load_and_encode_data(features, bg_path)
        if not is_nn:
            _check_feature_compatibility(model, data_context["feature_names"])
            expected_order = _expected_feature_order(model)
            if expected_order:
                _align_to_model_order(data_context, expected_order)

        prediction_data = data_context["encoded_input_df"].values

        # --- STEP 3: Run Prediction ---
        if is_nn:
            pred_val = int(
                np.argmax(model.predict(prediction_data, verbose=0), axis=1)[0]
            )
        else:
            pred_val = int(model.predict(prediction_data)[0])

        # --- STEP 3.5: Model Library Lookup ---
        model_hash = None
        meta = None
        try:
            model_hash = _sha256_file(model_path)
            meta = _find_meta_by_hash(model_hash)
        except Exception:
            pass

        # --- STEP 3.5a: LLM Algorithm Selector ---
        llm_selection = None
        try:
            insp = (meta or {}).get("inspection", {})
            llm_selection = suggest_algorithms(
                model_type=insp.get("model_type", type(model).__name__),
                n_features=insp.get("n_features", data_context["encoded_input_df"].shape[1]),
                feature_names=insp.get("feature_names"),
                n_classes=insp.get("n_classes"),
                is_classifier=is_classifier,
                is_nn=is_nn,
                has_real_bg=not data_context["bg_is_synthetic"],
                pred_val=pred_val,
            )
        except Exception:
            logger.warning(
                "LLM algorithm selector failed for report %s; running all explainers unfiltered.",
                report_id, exc_info=True,
            )

        recommended_algos = set(llm_selection["recommended"]) if llm_selection else None

        # --- STEP 3.5b: Baseline Comparison ---
        baseline_result = {"has_baseline": False}
        try:
            if meta:
                slug = meta["filename"].rsplit(".", 1)[0]
                baseline_path = _MODELS_BASELINES_FOLDER / f"{slug}.baseline.json"
                if baseline_path.exists():
                    importances = meta.get("inspection", {}).get("top_importances")
                    baseline_result = compare_to_baseline(
                        features, pred_val, baseline_path, importances
                    )
        except Exception as e:
            baseline_result = {"has_baseline": False, "error": str(e)}

        # --- STEP 3.5c: LLM Anomaly Analyst ---
        if baseline_result.get("has_baseline"):
            try:
                llm_anomaly_text = analyze_anomaly(
                    predicted_class=baseline_result["predicted_class"],
                    anomaly_score=baseline_result["anomaly_score"],
                    top_deviations=baseline_result.get("top_deviations", []),
                    model_type=type(model).__name__,
                )
                baseline_result["llm_analysis"] = llm_anomaly_text
            except Exception:
                logger.warning(
                    "LLM anomaly analyst failed for report %s.", report_id, exc_info=True,
                )
                baseline_result["llm_analysis"] = None

        # --- STEP 4: Run XAI Algorithms (filtered by LLM selector) ---
        explainers = [
            ShapExplainer(model, data_context, is_classifier, is_nn, pred_val),
            LimeExplainer(model, data_context, is_classifier, is_nn, pred_val),
            DiceExplainer(model, data_context, is_classifier, is_nn, pred_val),
            AnchorsExplainer(model, data_context, is_classifier, is_nn, pred_val),
            IntegratedGradientsExplainer(
                model, data_context, is_classifier, is_nn, pred_val
            ),
        ]

        xai_narrative = ""
        plots = {}
        weights_dict = {}
        shap_uncertainty = {}
        shap_values_meta = {}
        pdp_data = []

        for explainer in explainers:
            algo_name = _EXPLAINER_ALGO_NAME.get(
                type(explainer).__name__, type(explainer).__name__
            )
            try:
                if recommended_algos is not None and algo_name not in recommended_algos:
                    xai_narrative += f"{algo_name} skipped by LLM advisor.\n"
                    continue

                res = explainer.explain(output_dir, report_id)
                if res.get("narrative"):
                    xai_narrative += f"{res['narrative']}\n"
                plots.update(res.get("plots", {}))

                if "weights" in res:
                    cls_name = explainer.__class__.__name__.lower()
                    if "shap" in cls_name:
                        weights_dict["shap"] = res["weights"]
                    elif "lime" in cls_name:
                        weights_dict["lime"] = res["weights"]

                if "shap_uncertainty" in res:
                    shap_uncertainty = res["shap_uncertainty"]
                if "base_value" in res:
                    shap_values_meta = {"base": res["base_value"], "output": res.get("output_value")}

            except Exception as e:
                xai_narrative += (
                    f"\n[Error in {explainer.__class__.__name__}: {str(e)}]"
                )

        # --- STEP 4.5: Partial Dependence Plots ---
        if data_context.get("shap_weights") and not is_nn:
            try:
                pdp = PDPExplainer(model, data_context, is_classifier, is_nn, pred_val)
                pdp_result = pdp.explain(output_dir, report_id)
                if pdp_result.get("narrative"):
                    xai_narrative += f"\n{pdp_result['narrative']}\n"
                plots.update(pdp_result.get("plots", {}))
                pdp_data = pdp_result.get("pdp_data", [])

                try:
                    pdp_llm_text = analyze_pdp(
                        pdp_result.get("pdp_data", []), pred_val, type(model).__name__
                    )
                    if pdp_llm_text:
                        xai_narrative += f"\n{pdp_llm_text}\n"
                except Exception:
                    logger.warning(
                        "LLM PDP interpretation failed for report %s.", report_id, exc_info=True,
                    )
            except Exception as e:
                xai_narrative += f"\n[Error in PDPExplainer: {str(e)}]"

        # --- STEP 4.6: SHAP/LIME Consistency Check ---
        consistency_check = None
        if weights_dict.get("shap") and weights_dict.get("lime"):
            try:
                consistency_check = _consistency_check(
                    weights_dict["shap"], weights_dict["lime"], data_context["feature_names"]
                )
            except Exception:
                pass

        # Convert LIME conditions to feature names and retain the strongest weights.
        lime_features = {}
        # The same logic as in the _consistency_check() function.
        # Use an empty dictionary if LIME weights are missing to avoid errors.
        for condition, weight in (weights_dict.get("lime") or {}).items() :
            name = _extract_lime_feature(condition, data_context["feature_names"])
            if name not in lime_features or abs(weight) > abs(lime_features[name]):
                lime_features[name] = weight

        # Determine the model name.
        if meta is not None:
            model_name = meta["name"]
        else:
            model_name = model_display_name

        # Build the Features_to_attack payload for tabular models.
        features_to_attack_tabular = build_tabular_features_to_attack(model_name, weights_dict.get("shap"), lime_features)

        # --- STEP 4.7: Flat Local Neighborhood Detection ---
        # When no real background CSV is provided, the synthetic background is just
        # small noise around the single input row. A shallow/regularized model can
        # easily produce identical predictions across that whole neighborhood, which
        # makes SHAP/LIME/PDP all report ~zero contribution for every feature even
        # though the model may rely heavily on those features globally.
        flat_neighborhood_warning = None
        if data_context.get("bg_is_synthetic"):
            _FLAT_THRESH = 1e-6
            shap_w = weights_dict.get("shap") or {}
            lime_w = weights_dict.get("lime") or {}
            shap_flat = bool(shap_w) and all(abs(v) < _FLAT_THRESH for v in shap_w.values())
            lime_flat = bool(lime_w) and all(abs(v) < _FLAT_THRESH for v in lime_w.values())
            if shap_flat and lime_flat:
                flat_neighborhood_warning = (
                    "No local sensitivity detected: SHAP and LIME both report "
                    "near-zero contributions for every feature around this input. "
                    "No real background CSV was provided, so the synthetic "
                    "background (small noise around this single input) may not be "
                    "wide enough to cross this model's decision boundaries. Upload "
                    "a real background CSV for more informative local explanations."
                )
                xai_narrative += f"\n[{flat_neighborhood_warning}]\n"

        # --- STEP 4.8: Plain-language chart captions (templates, no LLM) ---
        plot_captions = {}
        try:
            plot_captions = build_tabular_captions(
                plots,
                shap_weights=weights_dict.get("shap"),
                shap_base=shap_values_meta.get("base"),
                shap_output=shap_values_meta.get("output"),
                shap_uncertainty=shap_uncertainty,
                lime_weights=weights_dict.get("lime"),
                pdp_data=pdp_data,
                consistency=consistency_check,
                is_classifier=is_classifier,
                pred_val=pred_val,
                flat_warning=bool(data_context.get("bg_is_synthetic")),
            )
        except Exception:
            logger.warning("Caption generation failed for report %s.", report_id, exc_info=True)

        # --- STEP 5: Risk Scoring ---
        impact = features.get("impactValue", 0)
        likelihood = features.get("likelihoodValue", 0)
        total_risk, risk_class = calculate_risk_and_class(impact, likelihood)

        # File naming setups
        json_filename = f"{report_id}.json"
        pdf_filename = f"{report_id}.pdf"

        json_path = output_dir / json_filename
        pdf_path = output_dir / pdf_filename

        # --- STEP 6: Separate Path Logic for PDF vs JSON ---

        # Plain filenames for the PDF generation engine (so it finds them in output_dir)
        pdf_plots = {k: Path(v).name for k, v in plots.items()}

        # Prefix the report's own folder (reports/<report_id>/) for the JSON client output
        json_plots = {k: f"reports/{report_id}/{Path(v).name}" for k, v in plots.items()}

        # Generate automated PDF summary attachment using clean filenames
        pdf_report_data = {
            "reportId": report_id,
            "prediction": float(pred_val),
            "xai_rationale": {"narrative": xai_narrative.strip()},
            "plots": pdf_plots,
            "baseline_comparison": baseline_result,
            "llm_advisory": llm_selection,
            "xai_consistency": consistency_check,
            "shap_uncertainty": shap_uncertainty,
            "flat_neighborhood_warning": flat_neighborhood_warning,
            "plot_captions": plot_captions,
        }
        generate_pdf_report(pdf_report_data, pdf_path)

        # Build custom JSON payload (without risk_summary, with weights, with reports/ paths)
        json_report_data = {
            "Features_to_attack": features_to_attack_tabular,
            "reportId": report_id,
            "prediction": float(pred_val),
            "xai_rationale": {"narrative": xai_narrative.strip()},
            "plots": json_plots,
            "weights": weights_dict,
            "baseline_comparison": baseline_result,
            "llm_advisory": llm_selection,
            "xai_consistency": consistency_check,
            "shap_uncertainty": shap_uncertainty,
            "flat_neighborhood_warning": flat_neighborhood_warning,
            "plot_captions": plot_captions,
        }

        # Save out clean JSON block
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(json_report_data, f, indent=2, ensure_ascii=False)

        # --- STEP 7: Persist to Database ---
        try:
            db_report = Report(
                id=report_id,
                ip_address=features.get("ipAddress", "N/A"),
                role=features.get("networkRole", "N/A"),
                role_confidence=features.get("roleConfidence", 0.0),
                impact=impact,
                likelihood=likelihood,
                total_risk=total_risk,
                risk_class=risk_class,
                user_id=user_id,
                json_path=f"{report_id}/{json_filename}",
                pdf_path=f"{report_id}/{pdf_filename}",
            )
            db.session.add(db_report)
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise

        return {
            "json": f"/reports/{report_id}/{json_filename}",
            "pdf": f"/reports/{report_id}/{pdf_filename}",
        }

    finally:
        # Clean up throwaway per-request uploads only — never a permanent
        # Model Library file resolved directly via model_ref (cleanup=False).
        if cleanup:
            Path(model_path).unlink(missing_ok=True)
            if bg_path:
                Path(bg_path).unlink(missing_ok=True)
        # The input grid file is always a per-request upload.
        if input_path:
            Path(input_path).unlink(missing_ok=True)
