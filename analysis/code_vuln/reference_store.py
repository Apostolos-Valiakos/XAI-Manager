# analysis/code_vuln/reference_store.py
"""
Builds and caches the labeled neighbor database used for code-vulnerability
k-NN predictions.

Why this recomputes embeddings instead of reusing the shipped
`codebert_train.pkl` (22,792 x 768): that file is a bare numpy array with no
row IDs, and the only labeled data available (CVE/CWE/CVSS columns) is the
much smaller reference CSV (~100+ rows). There is no reliable way to map rows
of the unlabeled 22,792-row matrix onto the labeled CSV rows, so using it
directly risks silently pairing embeddings with the wrong labels — which for a
vulnerability-severity tool is worse than just having a smaller reference set.
Instead, every row of the labeled CSV is re-embedded with the same encoder
used for queries (see encoder.py), guaranteeing correct alignment. If a full
label set aligned to the big matrix becomes available later, point this
function at that CSV/row-order and nothing else needs to change.
"""
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .encoder import embed_batch

logger = logging.getLogger(__name__)

CODE_COLUMN = "METHOD_CHANGE_code"


def _cache_paths(cache_dir: Path, slug: str):
    return (
        cache_dir / f"{slug}.embeddings.npy",
        cache_dir / f"{slug}.records.json",
    )


def build_or_load_reference(csv_path: str, cache_dir: str, slug: str, force_rebuild: bool = False) -> dict:
    """
    Returns {"embeddings": ndarray(N, 768), "records": list[dict]}, aligned
    row-for-row, for the labeled code-vulnerability CSV at `csv_path`.

    Embeddings are cached to `<cache_dir>/<slug>.embeddings.npy` (+ a matching
    `.records.json`) so repeated report requests against the same reference
    set don't re-run CodeBERT over it every time.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    emb_path, rec_path = _cache_paths(cache_dir, slug)

    if not force_rebuild and emb_path.exists() and rec_path.exists():
        try:
            embeddings = np.load(emb_path)
            with open(rec_path, encoding="utf-8") as f:
                records = json.load(f)
            if len(records) == embeddings.shape[0]:
                return {"embeddings": embeddings, "records": records}
            logger.warning("Reference cache size mismatch for '%s'; rebuilding.", slug)
        except Exception:
            logger.warning("Reference cache for '%s' is corrupt; rebuilding.", slug, exc_info=True)

    df = pd.read_csv(csv_path)
    if CODE_COLUMN not in df.columns:
        raise ValueError(f"Reference CSV is missing the required '{CODE_COLUMN}' column")

    df = df[df[CODE_COLUMN].notna() & (df[CODE_COLUMN].astype(str).str.strip() != "")]
    if df.empty:
        raise ValueError("Reference CSV has no rows with non-empty code")

    # NaN -> None so the records are clean JSON (NaN isn't valid JSON)
    records = json.loads(df.to_json(orient="records"))
    codes = [str(r[CODE_COLUMN]) for r in records]

    logger.info(
        "Encoding %d reference code snippets for '%s' (first build; cached afterward at %s).",
        len(codes), slug, emb_path,
    )
    embeddings = embed_batch(codes)

    np.save(emb_path, embeddings)
    with open(rec_path, "w", encoding="utf-8") as f:
        json.dump(records, f)

    return {"embeddings": embeddings, "records": records}
