# analysis/code_vuln/encoder.py
"""
CodeBERT embedding encoder.

Loaded lazily (and only once, behind a lock) since transformers/torch and the
~500MB model weights are only needed when a code-vulnerability model is
actually used. The exact pooling strategy used here (attention-masked mean
pooling over the last hidden layer) does not need to match however
`codebert_train.pkl` was originally produced: this module is used to embed
BOTH the reference set and every query, so as long as it's internally
consistent, cosine similarity between the two is meaningful.
"""
import logging
import threading

import numpy as np

logger = logging.getLogger(__name__)

_MODEL_NAME = "microsoft/codebert-base"
_MAX_LENGTH = 512  # CodeBERT's positional embedding limit

_lock = threading.Lock()
_tokenizer = None
_model = None


def _load():
    global _tokenizer, _model
    if _model is not None:
        return
    with _lock:
        if _model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        logger.info("Loading %s (first use only; cached in-process afterward)...", _MODEL_NAME)
        _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
        _model = AutoModel.from_pretrained(_MODEL_NAME)
        _model.eval()
        torch.set_grad_enabled(False)


def embed_code(code: str) -> tuple[np.ndarray, int, bool]:
    """
    Encode one source-code snippet into a 768-dim CodeBERT embedding.

    Returns (embedding, token_count, truncated):
      - embedding: float32 ndarray, shape (768,)
      - token_count: number of tokens actually fed to the model (<= 512)
      - truncated: True if the snippet was longer than the 512-token window
    """
    if not code or not code.strip():
        raise ValueError("code must be a non-empty string")

    _load()
    import torch

    full_ids = _tokenizer(code, truncation=False)["input_ids"]
    enc = _tokenizer(
        code,
        return_tensors="pt",
        truncation=True,
        max_length=_MAX_LENGTH,
        padding=False,
    )
    token_count = int(enc["input_ids"].shape[1])
    truncated = len(full_ids) > _MAX_LENGTH

    with torch.no_grad():
        out = _model(**enc)

    last_hidden = out.last_hidden_state[0]  # (tokens, 768)
    mask = enc["attention_mask"][0].unsqueeze(-1).float()  # (tokens, 1)
    summed = (last_hidden * mask).sum(dim=0)
    counts = mask.sum(dim=0).clamp(min=1.0)
    pooled = (summed / counts).cpu().numpy().astype(np.float32)

    return pooled, token_count, truncated


def embed_batch(codes: list[str]) -> np.ndarray:
    """Encode many snippets (used once, to build the reference embedding cache)."""
    return np.vstack([embed_code(c)[0] for c in codes])
