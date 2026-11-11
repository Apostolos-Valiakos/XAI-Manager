# analysis/code_vuln/remote_predictor.py
"""
Adapter for a code-vulnerability model hosted as a live prediction endpoint
(e.g. https://dev.sodasense.uop.gr/xtrust6g/vulimpact/predict) instead of a
local CodeBERT embeddings matrix + reference CSV. Same input contract
({"code": "..."}), same k-NN-style response shape as predictor.predict() —
this just calls out over HTTP instead of running the model in-process, and
normalizes the response so the rest of the pipeline (report generation,
narrative, DB row) can treat a remote prediction identically to a local one.

The remote response has been observed to omit some fields the local
predictor always fills in (attack_vector, privileges_required,
user_interaction, scope, base_severity) — report_generation.py's CVSS
table already skips any metric key that's missing, so this is handled by
construction, not by guessing values that weren't actually returned.
"""
import logging

import requests

from .predictor import _mode

logger = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 60  # observed ~20s for a single prediction; leave headroom


def severity_band(score) -> str | None:
    """
    Maps a CVSS base score to its official qualitative severity band
    (CVSS v3.1 §5): 0.0 None, 0.1-3.9 Low, 4.0-6.9 Medium, 7.0-8.9 High,
    9.0-10.0 Critical. Used when the remote endpoint doesn't return
    base_severity directly, so this is read off the standard, not guessed.
    """
    if score is None:
        return None
    score = float(score)
    if score >= 9.0:
        return "CRITICAL"
    if score >= 7.0:
        return "HIGH"
    if score >= 4.0:
        return "MEDIUM"
    if score > 0.0:
        return "LOW"
    return "NONE"


def predict_remote(
    code: str,
    endpoint_url: str,
    auth_header_name: str | None = None,
    auth_header_value: str | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict:
    """
    POSTs {"code": code} to endpoint_url and normalizes the JSON response
    into the same shape analysis.code_vuln.predictor.predict() returns, so
    downstream report generation doesn't need to know whether a prediction
    came from the local CodeBERT pipeline or a remote one.
    """
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if auth_header_name and auth_header_value:
        headers[auth_header_name] = auth_header_value

    resp = requests.post(endpoint_url, json={"code": code}, headers=headers, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    neighbors = data.get("neighbors") or []
    severity = data.get("severity_score") or {}

    data["neighbors"] = neighbors
    data["predicted_base_severity"] = severity_band(severity.get("average"))
    data["predicted_cwe"] = _mode([n.get("cwe_id") for n in neighbors]) if neighbors else None
    data.setdefault("k", len(neighbors))
    # The remote backend's reference-set size isn't exposed by this response shape.
    data.setdefault("reference_set_size", None)
    data.setdefault("token_count", None)
    data.setdefault("truncated", None)

    return data
