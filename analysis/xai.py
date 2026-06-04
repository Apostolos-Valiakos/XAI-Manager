# analysis/xai.py
import os
import json
import joblib
import numpy as np
from pathlib import Path
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import warnings

warnings.filterwarnings("ignore", message="X does not have valid feature names")

# Local imports
from models import db, Report
from .data_utils import load_and_encode_data
from .report_generation import generate_pdf_report
from .risk_assessment import calculate_risk_and_class
from .xai_algos.shap_exp import ShapExplainer
from .xai_algos.lime_exp import LimeExplainer
from .xai_algos.dice_exp import DiceExplainer
from .xai_algos.anchors_exp import AnchorsExplainer
from .xai_algos.ig_exp import IntegratedGradientsExplainer


def run_agnostic_xai_task(
    model_path, features, output_dir_str, report_id, bg_path, user_id
):
    output_dir = Path(output_dir_str)
    is_nn = False
    is_classifier = False

    try:
        # --- STEP 1: Load Model ---
        ext = Path(model_path).suffix.lower()
        if ext == ".h5":
            from tensorflow.keras.models import load_model

            model = load_model(model_path)
            is_nn = is_classifier = True
        else:
            model = joblib.load(model_path)
            is_classifier = hasattr(model, "predict_proba")

        # --- STEP 2: Prepare Data ---
        data_context = load_and_encode_data(features, bg_path)
        prediction_data = data_context["encoded_input_df"].values

        # --- STEP 3: Run Prediction ---
        if is_nn:
            pred_val = int(
                np.argmax(model.predict(prediction_data, verbose=0), axis=1)[0]
            )
        else:
            pred_val = int(model.predict(prediction_data)[0])

        # --- STEP 4: Run All XAI Algorithms ---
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

        for explainer in explainers:
            try:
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

            except Exception as e:
                xai_narrative += (
                    f"\n[Error in {explainer.__class__.__name__}: {str(e)}]"
                )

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

        # Prepend 'reports/' folder directory strictly for the JSON client output
        json_plots = {k: f"reports/{Path(v).name}" for k, v in plots.items()}

        # Generate automated PDF summary attachment using clean filenames
        pdf_report_data = {
            "reportId": report_id,
            "prediction": float(pred_val),
            "xai_rationale": {"narrative": xai_narrative.strip()},
            "plots": pdf_plots,
        }
        generate_pdf_report(pdf_report_data, pdf_path)

        # Build custom JSON payload (without risk_summary, with weights, with reports/ paths)
        json_report_data = {
            "reportId": report_id,
            "prediction": float(pred_val),
            "xai_rationale": {"narrative": xai_narrative.strip()},
            "plots": json_plots,
            "weights": weights_dict,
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
                json_path=json_filename,
                pdf_path=pdf_filename,
            )
            db.session.add(db_report)
            db.session.commit()
        except Exception:
            db.session.rollback()
            raise

        return {
            "json": f"/reports/{json_filename}",
            "pdf": f"/reports/{pdf_filename}",
        }

    finally:
        # Always clean up uploaded temp files
        Path(model_path).unlink(missing_ok=True)
        if bg_path:
            Path(bg_path).unlink(missing_ok=True)
