# analysis/code_vuln/predictor.py
"""
k-NN prediction over the code-vulnerability reference set.

Given a source-code snippet, finds its k most similar historical
vulnerability-fix methods (by cosine similarity of CodeBERT embeddings) and
aggregates their known CVSS metrics. This *is* the explanation: every
prediction is directly backed by the list of real CVEs it was derived from,
so no separate SHAP/LIME step is applicable or run for this model type.
"""
import numpy as np

from .encoder import embed_code

# Standard CVSS v3.1 qualitative severity ordering (low -> high). Used only to
# turn each field into a human-readable numeric average/std across the k
# neighbors; the full categorical distribution is always returned in "values"
# too, so nothing is lost by this simplification.
_ORDINAL_SCALES = {
    "CVE_cvss3_attack_vector": ["PHYSICAL", "LOCAL", "ADJACENT_NETWORK", "NETWORK"],
    "CVE_cvss3_attack_complexity": ["LOW", "HIGH"],
    "CVE_cvss3_privileges_required": ["NONE", "LOW", "HIGH"],
    "CVE_cvss3_user_interaction": ["NONE", "REQUIRED"],
    "CVE_cvss3_scope": ["UNCHANGED", "CHANGED"],
    "CVE_cvss3_confidentiality_impact": ["NONE", "LOW", "HIGH"],
    "CVE_cvss3_integrity_impact": ["NONE", "LOW", "HIGH"],
    "CVE_cvss3_availability_impact": ["NONE", "LOW", "HIGH"],
    "CVE_cvss3_base_severity": ["NONE", "LOW", "MEDIUM", "HIGH", "CRITICAL"],
}

_RESPONSE_KEY = {
    "CVE_cvss3_attack_vector": "attack_vector",
    "CVE_cvss3_attack_complexity": "attack_complexity",
    "CVE_cvss3_privileges_required": "privileges_required",
    "CVE_cvss3_user_interaction": "user_interaction",
    "CVE_cvss3_scope": "scope",
    "CVE_cvss3_confidentiality_impact": "confidentiality_impact",
    "CVE_cvss3_integrity_impact": "integrity_impact",
    "CVE_cvss3_availability_impact": "availability_impact",
    "CVE_cvss3_base_severity": "base_severity",
}

_NUMERIC_FIELDS = {"CVE_cvss3_base_score": "severity_score"}

DEFAULT_K = 5


def _cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    q = query / (np.linalg.norm(query) + 1e-12)
    m = matrix / (np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12)
    return m @ q


def _mode(values: list):
    values = [v for v in values if v not in (None, "")]
    if not values:
        return None
    return max(set(values), key=values.count)


def predict(code: str, reference: dict, k: int = DEFAULT_K) -> dict:
    """
    Predicts CVSS-style vulnerability metrics for a source-code snippet.

    `reference` is the dict returned by reference_store.build_or_load_reference:
    {"embeddings": ndarray(N, 768), "records": list[dict]}.
    """
    embeddings = reference["embeddings"]
    records = reference["records"]
    k = min(k, len(records))
    if k == 0:
        raise ValueError("Reference set is empty; cannot compute neighbors")

    query_vec, token_count, truncated = embed_code(code)
    sims = _cosine_similarity(query_vec, embeddings)
    top_idx = np.argsort(sims)[::-1][:k]

    neighbor_records = [records[i] for i in top_idx]
    neighbor_sims = [float(sims[i]) for i in top_idx]

    metrics = {}

    for csv_col, resp_key in _NUMERIC_FIELDS.items():
        vals = [r.get(csv_col) for r in neighbor_records]
        nums = [float(v) for v in vals if v is not None]
        metrics[resp_key] = {
            "average": round(float(np.mean(nums)), 4) if nums else None,
            "std": round(float(np.std(nums)), 4) if nums else None,
            "values": vals,
        }

    for csv_col, scale in _ORDINAL_SCALES.items():
        resp_key = _RESPONSE_KEY[csv_col]
        vals = [r.get(csv_col) for r in neighbor_records]
        idxs = [scale.index(v) for v in vals if v in scale]
        metrics[resp_key] = {
            "average": round(float(np.mean(idxs)), 4) if idxs else None,
            "std": round(float(np.std(idxs)), 4) if idxs else None,
            "values": vals,
        }

    neighbors = [
        {
            "cwe_id": r.get("CWE_cwe_id"),
            "cwe_name": r.get("CWE_cwe_name"),
            "cve_id": r.get("CVE_cve_id"),
            "repo_url": r.get("FIXES_repo_url"),
            "similarity": round(sim, 6),
        }
        for r, sim in zip(neighbor_records, neighbor_sims)
    ]

    return {
        **metrics,
        "neighbors": neighbors,
        "predicted_base_severity": _mode([r.get("CVE_cvss3_base_severity") for r in neighbor_records]),
        "predicted_cwe": _mode([r.get("CWE_cwe_id") for r in neighbor_records]),
        "token_count": token_count,
        "truncated": truncated,
        "reference_set_size": len(records),
        "k": k,
    }
