import json
import numpy as np
from pathlib import Path

_BASELINES_DIR = Path("models") / "baselines"


def save_baseline(slug: str, samples: dict) -> Path:
    """
    Persist one JSON sample per class.
    samples = {"0": {feature: value, ...}, "1": {...}}
    """
    _BASELINES_DIR.mkdir(parents=True, exist_ok=True)
    path = _BASELINES_DIR / f"{slug}.baseline.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(samples, f, indent=2, ensure_ascii=False)
    return path


def compare_to_baseline(
    input_features: dict,
    predicted_class,
    baseline_path: Path,
    feature_importances: list | None = None,
) -> dict:
    """
    Compare input_features against the baseline sample for predicted_class.

    Returns a dict with:
      has_baseline   : True
      predicted_class: int
      anomaly_score  : float 0-1 (importance-weighted mean relative deviation)
      top_deviations : list of top-10 features by deviation
    """
    with open(baseline_path, encoding="utf-8") as f:
        baselines = json.load(f)

    cls_key = str(predicted_class)
    if cls_key not in baselines:
        return {"has_baseline": True, "predicted_class": predicted_class,
                "anomaly_score": None, "error": f"No baseline for class {cls_key}"}

    baseline_sample = baselines[cls_key]

    # Build importance weight map (index → weight) if available
    importance_map: dict[str, float] = {}
    if feature_importances:
        total = sum(item["importance"] for item in feature_importances)
        if total > 0:
            for item in feature_importances:
                name = item.get("name")
                if name:
                    importance_map[name] = item["importance"] / total

    deviations = []
    for feat, input_val in input_features.items():
        if feat not in baseline_sample:
            continue
        base_val = baseline_sample[feat]

        try:
            iv = float(input_val)
            bv = float(base_val)
            rel_dev = abs(iv - bv) / (abs(bv) + 1e-9)
        except (TypeError, ValueError):
            # Categorical: 0 if equal, 1 if different
            rel_dev = 0.0 if str(input_val) == str(base_val) else 1.0
            iv = input_val
            bv = base_val

        weight = importance_map.get(feat, None)
        deviations.append({
            "feature": feat,
            "input_value": iv,
            "baseline_value": bv,
            "relative_deviation": round(rel_dev, 4),
            "weight": weight,
        })

    if not deviations:
        return {"has_baseline": True, "predicted_class": predicted_class,
                "anomaly_score": 0.0, "top_deviations": []}

    # Anomaly score: importance-weighted mean, fallback to simple mean
    rel_devs = np.array([d["relative_deviation"] for d in deviations])
    weights = np.array([d["weight"] if d["weight"] is not None else np.nan
                        for d in deviations])

    if not np.all(np.isnan(weights)):
        # Fill missing weights with the mean of known weights
        mean_w = np.nanmean(weights)
        weights = np.where(np.isnan(weights), mean_w, weights)
        weights /= weights.sum()
        raw_score = float(np.dot(rel_devs, weights))
    else:
        raw_score = float(np.mean(rel_devs))

    # Clip at 95th percentile of rel_devs to avoid single outlier dominating
    p95 = float(np.percentile(rel_devs, 95)) if len(rel_devs) >= 20 else float(np.max(rel_devs))
    normaliser = max(p95, 1e-9)
    anomaly_score = float(np.clip(raw_score / normaliser, 0.0, 1.0))

    # Top-10 deviations (strip weight from output)
    top = sorted(deviations, key=lambda x: x["relative_deviation"], reverse=True)[:10]
    top_clean = [
        {k: v for k, v in d.items() if k != "weight"}
        for d in top
    ]

    return {
        "has_baseline": True,
        "predicted_class": int(predicted_class),
        "anomaly_score": round(anomaly_score, 4),
        "top_deviations": top_clean,
    }
