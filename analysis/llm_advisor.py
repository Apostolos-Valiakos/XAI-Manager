# analysis/llm_advisor.py
import json
import logging
import os
import requests

logger = logging.getLogger(__name__)

_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "mistral")
_TIMEOUT = int(os.getenv("OLLAMA_TIMEOUT", "60"))  # seconds; CPU-only inference is much slower
# Set OLLAMA_NUM_GPU=0 to force CPU-only inference (workaround for broken/incompatible
# CUDA setups where GPU offload crashes the Ollama server); leave unset to let Ollama
# auto-detect GPU offload as usual.
_OLLAMA_NUM_GPU = os.getenv("OLLAMA_NUM_GPU")


def _call_ollama(prompt: str) -> str | None:
    """POST to Ollama /api/chat and return the response text, or None on any failure."""
    payload = {
        "model": _OLLAMA_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
    }
    if _OLLAMA_NUM_GPU is not None:
        payload["options"] = {"num_gpu": int(_OLLAMA_NUM_GPU)}

    try:
        resp = requests.post(
            f"{_OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=_TIMEOUT,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"]
    except requests.exceptions.RequestException:
        logger.warning(
            "Ollama unreachable at %s (model=%s); LLM advisory skipped for this report.",
            _OLLAMA_BASE_URL, _OLLAMA_MODEL, exc_info=True,
        )
        return None
    except Exception:
        logger.warning(
            "Unexpected error calling Ollama at %s; LLM advisory skipped for this report.",
            _OLLAMA_BASE_URL, exc_info=True,
        )
        return None


def _enforce_constraints(result: dict, is_classifier: bool, is_nn: bool, has_real_bg: bool):
    """Move algorithms to skip if they fail hard constraints, regardless of LLM output."""
    force_skip = set()
    if not (is_classifier and has_real_bg):
        force_skip.add("DiCE")
    if not is_classifier:
        force_skip.add("Anchors")
    if not is_nn:
        force_skip.add("IntegratedGradients")

    result["recommended"] = [a for a in result.get("recommended", []) if a not in force_skip]
    existing_skip = set(result.get("skip", []))
    result["skip"] = list(existing_skip | force_skip)


def suggest_algorithms(
    model_type: str,
    n_features: int,
    feature_names: list | None,
    n_classes: int | None,
    is_classifier: bool,
    is_nn: bool,
    has_real_bg: bool,
    pred_val,
) -> dict | None:
    """
    Ask the LLM which XAI algorithms are appropriate for this model/input.
    Returns {"recommended": [...], "skip": [...], "rationale": "..."} or None if Ollama
    is unreachable.
    """
    kind = "classifier" if is_classifier else "regressor"
    classes_str = f"{n_classes} classes" if n_classes else "unknown number of classes"
    feat_str = f"{n_features} features"
    if feature_names:
        sample = ", ".join(str(f) for f in feature_names[:5])
        if len(feature_names) > 5:
            sample += f", ... ({len(feature_names)} total)"
        feat_str += f" (sample: {sample})"

    prompt = f"""You are an XAI algorithm advisor. Return JSON only — no prose, no markdown fences.

Model: {model_type}, {feat_str}, {kind}, {classes_str}.
Prediction output: {pred_val}

Available algorithms and their hard constraints:
- SHAP: always feasible for any model type
- LIME: always feasible for any model type
- DiCE: requires BOTH a real background CSV (available: {str(has_real_bg).lower()}) AND a classifier
- Anchors: requires a classifier (is_classifier: {str(is_classifier).lower()})
- IntegratedGradients: requires a Keras .h5 neural network (is_nn: {str(is_nn).lower()})

Rules:
- Any algorithm that fails its hard constraint MUST be in "skip"
- "recommended" + "skip" must together contain exactly these 5 names: SHAP, LIME, DiCE, Anchors, IntegratedGradients
- Include a one-sentence justification per algorithm in "rationale"

Respond with exactly this JSON structure (fill in your values):
{{"recommended": ["SHAP", "LIME"], "skip": ["DiCE", "Anchors", "IntegratedGradients"], "rationale": "SHAP provides exact Shapley values for tree-based models. LIME gives a local linear approximation as a cross-check. DiCE skipped: no real background data. Anchors skipped: not applicable for regressors. IntegratedGradients skipped: not a neural network."}}"""

    raw = _call_ollama(prompt)
    if not raw:
        return None

    # Strip markdown code fences if the model wrapped its response
    raw = raw.strip()
    if "```" in raw:
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start >= 0 and end > start:
            raw = raw[start:end]

    try:
        result = json.loads(raw)
        if not isinstance(result.get("recommended"), list):
            logger.warning("Ollama response missing a 'recommended' list; got: %r", raw)
            return None
        _enforce_constraints(result, is_classifier, is_nn, has_real_bg)
        return result
    except (json.JSONDecodeError, KeyError, TypeError):
        logger.warning("Failed to parse Ollama JSON response; got: %r", raw, exc_info=True)
        return None


def analyze_anomaly(
    predicted_class,
    anomaly_score: float,
    top_deviations: list,
    model_type: str,
) -> str | None:
    """
    Ask the LLM to interpret the baseline anomaly score in natural language.
    Returns a 2–4 sentence plain-English string, or None if Ollama is unreachable.
    """
    devs_str = "\n".join(
        f"  - {d['feature']}: input={d['input_value']:.4g}, "
        f"baseline={d['baseline_value']:.4g}, deviation={d['relative_deviation']:.2f}x"
        for d in top_deviations[:5]
    )
    severity = "low" if anomaly_score < 0.3 else "moderate" if anomaly_score < 0.7 else "high"

    prompt = f"""You are an AI security analyst. Write 2–4 plain sentences interpreting the anomaly detection result below.
Do not use bullet points, headers, or markdown. Write for a network security operator deciding whether to investigate.

Model type: {model_type}
Predicted class: {predicted_class}
Anomaly score: {anomaly_score:.4f} ({severity} severity; 0 = identical to baseline, 1 = maximum deviation)

Top deviating features vs. class {predicted_class} baseline:
{devs_str}

Interpretation: is the input consistent with the baseline for this class, which deviations are most concerning, and what might they indicate?"""

    return _call_ollama(prompt)


def analyze_pdp(pdp_data: list, predicted_class, model_type: str) -> str | None:
    """
    Ask the LLM to interpret partial dependence plot (PDP) results in natural language.
    Returns a 2-4 sentence plain-English string, or None if Ollama is unreachable or
    there's nothing to interpret.
    """
    if not pdp_data:
        return None

    pdp_str = "\n".join(
        f"  - {d['feature']}: as it moves from {d['low']:.4g} to {d['high']:.4g}, "
        f"{d['ylabel']} {d['direction']} from {d['pred_low']:.4f} to {d['pred_high']:.4f}"
        for d in pdp_data
    )

    prompt = f"""You are a risk analyst interpreting partial dependence plot (PDP) results for a single prediction. Write 2-4 plain sentences. Do not use bullet points, headers, or markdown. Write for a risk analyst deciding how much weight to put on this prediction.

Model type: {model_type}
Predicted class: {predicted_class}

Partial dependence results (each line shows how the prediction changes as ONE feature varies
across its observed range, holding all other features fixed at this input's actual values):
{pdp_str}

Interpretation: which feature has the most consequential effect on the prediction, is there a
sharp threshold/decision-boundary crossing versus a gradual trend, and does this input sit close
to such a boundary? Explicitly note any feature that shows no local sensitivity (a flat curve)."""

    return _call_ollama(prompt)


def analyze_code_vulnerability(code: str, prediction: dict) -> str | None:
    """
    Ask the LLM to interpret a code-vulnerability k-NN prediction in natural
    language. Returns a 2-4 sentence plain-English string, or None if Ollama
    is unreachable.
    """
    neighbors = prediction.get("neighbors", [])
    neighbors_str = "\n".join(
        f"  - {n.get('cve_id')} ({n.get('cwe_id')}: {n.get('cwe_name')}), "
        f"similarity={n.get('similarity'):.3f}"
        for n in neighbors[:5]
    )
    severity = prediction.get("severity_score", {})
    base_sev = prediction.get("predicted_base_severity")

    prompt = f"""You are an application security analyst. Write 2-4 plain sentences interpreting the vulnerability-similarity prediction below, for a developer deciding whether to investigate this code. Do not use bullet points, headers, or markdown.

Predicted CVSS base severity (mode across nearest neighbors): {base_sev}
Predicted CVSS base score: average={severity.get('average')}, std={severity.get('std')}

Nearest historical vulnerability fixes (by code similarity):
{neighbors_str}

Code snippet under review:
{code[:1500]}

Interpretation: what kind of vulnerability class does this code most resemble, how confident should the reader be given the similarity scores and how much the neighbors agree with each other, and what would you check first?"""

    return _call_ollama(prompt)
