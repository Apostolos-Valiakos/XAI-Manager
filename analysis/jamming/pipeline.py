# analysis/jamming/pipeline.py
"""Batch analysis for the jamming CNN: predict, explain, plot. No DB / PDF here."""
import math
from pathlib import Path

import numpy as np

from . import plots
from ..captions import build_jamming_captions
from .explain import (
    jsr_label,
    batch_metrics,
    occlusion_map,
    scalar_shapley,
    select_drilldown,
)
from .model import OnnxJammingModel
from .preprocessing import (
    ALL_INPUTS,
    IMAGE_INPUT,
    SCALAR_FEATURE_NAMES,
    denormalise_scalars,
    load_input_file,
    load_norm,
    scalars_to_matrix,
)

MAX_DRILLDOWN = 20
DEFAULT_DRILLDOWN = 6
SHAP_BACKGROUND_SIZE = 8


def _finite_or_none(v):
    return float(v) if v is not None and math.isfinite(v) else None


def _parse_options(options: dict, n: int) -> tuple[list[int] | None, int]:
    explicit = options.get("explain_indices")
    if explicit is not None:
        if not isinstance(explicit, list) or not all(isinstance(i, int) for i in explicit):
            raise ValueError("'explain_indices' must be a list of integer sample indices")
        bad = [i for i in explicit if i < 0 or i >= n]
        if bad:
            raise ValueError(f"explain_indices out of range [0, {n - 1}]: {bad}")
        explicit = list(dict.fromkeys(explicit))[:MAX_DRILLDOWN]
    max_n = options.get("max_explain", DEFAULT_DRILLDOWN)
    if not isinstance(max_n, int) or not (0 <= max_n <= MAX_DRILLDOWN):
        raise ValueError(f"'max_explain' must be an integer between 0 and {MAX_DRILLDOWN}")
    return explicit, max_n


def _shap_background(z_all: np.ndarray) -> tuple[np.ndarray, str]:
    """Reference rows for Shapley: a batch sample if large enough, else the training mean."""
    if len(z_all) >= SHAP_BACKGROUND_SIZE:
        idx = np.random.default_rng(0).choice(len(z_all), SHAP_BACKGROUND_SIZE, replace=False)
        return z_all[np.sort(idx)], f"{SHAP_BACKGROUND_SIZE} random samples from this batch"
    return np.zeros((1, z_all.shape[1]), dtype=np.float32), "training-mean feature values"


def run_jamming_analysis(model_path, norm_path, input_path, options, output_dir: Path, report_id):
    norm = load_norm(norm_path)
    class_names = norm["class_names"]
    model = OnnxJammingModel(model_path)
    data = load_input_file(input_path, norm)
    inputs, y_true, jsr = data["inputs"], data["y_true"], data["jsr_db"]
    n = data["n"]

    explicit, max_n = _parse_options(options or {}, n)

    # --- Predict whole batch ---
    probs = model.predict_proba(inputs)
    if probs.shape[1] != len(class_names):
        raise ValueError(
            f"Model outputs {probs.shape[1]} classes but the normalisation file "
            f"lists {len(class_names)} class names"
        )
    y_pred = probs.argmax(1)
    metrics = batch_metrics(probs, class_names, y_true, jsr)

    plot_paths = {}
    plot_paths["Class Distribution"] = plots.plot_distribution(
        metrics, class_names, output_dir / f"{report_id}_jam_distribution.png"
    )
    if metrics.get("confusion_matrix"):
        plot_paths["Confusion Matrix"] = plots.plot_confusion(
            metrics["confusion_matrix"], class_names, output_dir / f"{report_id}_jam_confusion.png"
        )

    # --- Per-sample drilldown ---
    indices = explicit if explicit is not None else select_drilldown(probs, y_true, max_n)
    z_all = scalars_to_matrix(inputs)
    raw_all = denormalise_scalars(z_all, norm)
    background, background_desc = _shap_background(z_all)

    samples = []
    abs_shap = []
    for i in indices:
        c = int(y_pred[i])
        one = {k: inputs[k][i:i + 1] for k in ALL_INPUTS}

        sh = scalar_shapley(model, inputs[IMAGE_INPUT][i], z_all[i], background)
        shap_c = sh["values"][:, c]
        abs_shap.append(np.abs(shap_c))

        occ = occlusion_map(model, one, c)
        flat = np.argsort(occ.ravel())[::-1][:5]
        top_patches = [
            {"symbol": int(f // occ.shape[1]), "prb": int(f % occ.shape[1]),
             "log_odds_drop": round(float(occ.ravel()[f]), 4)}
            for f in flat
        ]

        sample = {
            "index": int(i),
            "predicted_class": class_names[c],
            "confidence": float(probs[i, c]),
            "probabilities": {class_names[k]: float(probs[i, k]) for k in range(len(class_names))},
            "true_class": class_names[int(y_true[i])] if y_true is not None and 0 <= y_true[i] < len(class_names) else None,
            "jsr_db": _finite_or_none(jsr[i]) if jsr is not None else None,
            "jsr_label": jsr_label(jsr[i]) if jsr is not None else None,
            "features": {name: float(v) for name, v in zip(SCALAR_FEATURE_NAMES, raw_all[i])},
            "shap": {name: float(v) for name, v in zip(SCALAR_FEATURE_NAMES, shap_c)},
            "shap_base_value": float(sh["base_value"][c]),
            "occlusion": {
                "patch": "1 OFDM symbol x 1 PRB (12 subcarriers), replaced by training mean",
                "metric": "drop in predicted-class log-odds (positive = region supported the prediction)",
                "map": np.round(occ, 4).tolist(),
                "symbol_importance": np.round(occ.sum(axis=1), 4).tolist(),
                "top_patches": top_patches,
            },
        }
        sample["correct"] = (
            sample["true_class"] == sample["predicted_class"] if sample["true_class"] else None
        )
        sample_plot = plots.plot_sample(
            sample, class_names, output_dir / f"{report_id}_jam_s{i}_shap.png"
        )
        occ_plot = plots.plot_occlusion(
            occ, norm["pilot_symbols"], class_names[c], int(i),
            output_dir / f"{report_id}_jam_s{i}_occlusion.png",
        )
        sample["plots"] = {"shap": sample_plot, "occlusion": occ_plot}
        samples.append(sample)

    global_shap = None
    if abs_shap:
        mean_abs = np.mean(abs_shap, axis=0)
        global_shap = {name: float(v) for name, v in zip(SCALAR_FEATURE_NAMES, mean_abs)}
        plot_paths["Scalar Feature Importance (SHAP)"] = plots.plot_global_shap(
            global_shap, output_dir / f"{report_id}_jam_global_shap.png", len(abs_shap)
        )

    captions = build_jamming_captions(
        metrics, class_names, global_shap, samples, norm["pilot_symbols"], plot_paths.keys()
    )

    return {
        "class_names": class_names,
        "source_format": data["source_format"],
        "metrics": metrics,
        "global_shap": global_shap,
        "shap_background": background_desc,
        "samples": samples,
        "plots": plot_paths,
        "captions": captions,
        "narrative": _narrative(metrics, global_shap, samples, class_names),
    }


def _narrative(metrics, global_shap, samples, class_names) -> str:
    dist = metrics["predicted_distribution"]
    n = metrics["n_samples"]
    parts = [
        f"Classified {n} resource grid(s). Predicted distribution: "
        + ", ".join(f"{k} {v}" for k, v in dist.items() if v) + "."
    ]
    if metrics.get("accuracy") is not None:
        parts.append(f"Accuracy against the supplied labels: {metrics['accuracy']:.1%}.")
        weak = [k for k, r in (metrics.get("per_class_recall") or {}).items() if r is not None and r < 0.9]
        if weak:
            parts.append("Classes with recall below 90%: " + ", ".join(weak) + ".")
        by_jsr = metrics.get("accuracy_by_jsr") or {}
        if by_jsr:
            worst = min(by_jsr.items(), key=lambda kv: kv[1]["accuracy"])
            if worst[1]["accuracy"] < 1.0:
                parts.append(f"Lowest accuracy at JSR {worst[0]} ({worst[1]['accuracy']:.1%}).")
    if global_shap:
        top = sorted(global_shap, key=global_shap.get, reverse=True)[:3]
        parts.append(
            "Across the explained samples, the scalar features with the largest influence "
            "on the predicted class were " + ", ".join(top) + "."
        )
    for s in samples:
        top_patch = s["occlusion"]["top_patches"][0] if s["occlusion"]["top_patches"] else None
        top_feat = max(s["shap"], key=lambda k: abs(s["shap"][k]))
        line = (
            f"Sample #{s['index']}: predicted '{s['predicted_class']}' ({s['confidence']:.1%})"
            + (f", true '{s['true_class']}'" if s["true_class"] else "")
            + f"; strongest scalar driver {top_feat} ({s['shap'][top_feat]:+.3f})"
        )
        if top_patch and top_patch["log_odds_drop"] > 0:
            line += (
                f"; most important grid region symbol {top_patch['symbol']}, "
                f"PRB {top_patch['prb']} (log-odds drop {top_patch['log_odds_drop']:+.2f})"
            )
        parts.append(line + ".")
    return "\n".join(parts)
