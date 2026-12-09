# analysis/jamming/explain.py
"""
Explainers for the jamming CNN.

* scalar_shapley   — exact interventional Shapley values for the 8 scalar
                     features (all 2^8 coalitions enumerated), image held fixed.
* occlusion_map    — confidence drop when each (symbol x PRB) patch of the
                     normalised grid is replaced by the training mean (0).
* batch_metrics    — class distribution, accuracy, confusion matrix, per-JSR accuracy.
"""
from itertools import combinations
from math import factorial

import numpy as np

from .preprocessing import IMAGE_INPUT, SCALAR_FEATURE_NAMES, matrix_to_scalars

N_SCALARS = len(SCALAR_FEATURE_NAMES)
PRB_WIDTH = 12  # subcarriers per physical resource block


def _all_coalitions(m: int) -> list[tuple[int, ...]]:
    return [c for r in range(m + 1) for c in combinations(range(m), r)]


def scalar_shapley(model, image: np.ndarray, z: np.ndarray, background: np.ndarray) -> dict:
    """
    Exact Shapley values of the 8 scalar inputs for one sample.

    image:      [14, 288, 2] normalised grid (held fixed for every coalition)
    z:          [8] normalised scalar features of the sample
    background: [B, 8] reference rows; features outside a coalition take the
                background value and the result is averaged over B
    Returns {"values": [8, C], "base_value": [C], "full_value": [C]}.
    """
    m = len(z)
    coalitions = _all_coalitions(m)
    b = background.shape[0]

    rows = np.empty((len(coalitions), b, m), dtype=np.float32)
    for i, c in enumerate(coalitions):
        rows[i] = background
        if c:
            rows[i][:, list(c)] = z[list(c)]
    rows = rows.reshape(-1, m)

    inputs = matrix_to_scalars(rows)
    inputs[IMAGE_INPUT] = np.broadcast_to(image, (rows.shape[0],) + image.shape)
    probs = model.predict_proba(inputs)
    v = probs.reshape(len(coalitions), b, -1).mean(axis=1)  # [2^m, C]
    value_of = {c: v[i] for i, c in enumerate(coalitions)}

    phi = np.zeros((m, v.shape[1]))
    for c in coalitions:
        s = len(c)
        if s == m:
            continue
        weight = factorial(s) * factorial(m - s - 1) / factorial(m)
        cset = set(c)
        for j in range(m):
            if j in cset:
                continue
            with_j = tuple(sorted(cset | {j}))
            phi[j] += weight * (value_of[with_j] - value_of[c])

    return {
        "values": phi,
        "base_value": value_of[()],
        "full_value": value_of[tuple(range(m))],
    }


def _log_odds(probs: np.ndarray, class_idx: int) -> np.ndarray:
    """log p_c - log sum_{k != c} p_k, computed without the 1 - p_c cancellation."""
    p = np.clip(probs.astype(np.float64), 1e-30, None)
    rest = np.delete(p, class_idx, axis=1).sum(axis=1)
    return np.log(p[:, class_idx]) - np.log(rest)


def occlusion_map(model, sample_inputs: dict, class_idx: int) -> np.ndarray:
    """
    Drop in the predicted class's log-odds when each (OFDM symbol, PRB) patch
    of the normalised grid is set to 0 (the training mean). Log-odds rather
    than raw probability because this CNN is routinely >99.99% confident, and
    a saturated softmax hides almost every occlusion effect.

    Scalar features are kept at their original values, so this isolates the
    image branch's sensitivity.

    sample_inputs: dict of single-sample arrays (leading dim 1)
    Returns [n_symbols, n_prb] array; positive = patch supported the prediction.
    """
    image = sample_inputs[IMAGE_INPUT][0]
    n_sym, n_sc = image.shape[:2]
    n_prb = n_sc // PRB_WIDTH

    occluded = np.repeat(image[None], n_sym * n_prb, axis=0)
    k = 0
    for s in range(n_sym):
        for p in range(n_prb):
            occluded[k, s, p * PRB_WIDTH:(p + 1) * PRB_WIDTH, :] = 0.0
            k += 1

    inputs = {
        name: (occluded if name == IMAGE_INPUT
               else np.broadcast_to(arr, (len(occluded),) + arr.shape[1:]))
        for name, arr in sample_inputs.items()
    }
    base = _log_odds(model.predict_proba(sample_inputs), class_idx)[0]
    occ = _log_odds(model.predict_proba(inputs), class_idx)
    return (base - occ).reshape(n_sym, n_prb)


def jsr_label(v) -> str:
    return "no jammer" if not np.isfinite(v) else f"{v:g} dB"


def batch_metrics(probs: np.ndarray, class_names: list[str], y_true=None, jsr_db=None) -> dict:
    y_pred = probs.argmax(1)
    n_cls = len(class_names)
    out = {
        "n_samples": int(len(y_pred)),
        "predicted_distribution": {
            class_names[c]: int((y_pred == c).sum()) for c in range(n_cls)
        },
        "mean_confidence": float(probs.max(1).mean()),
        "has_labels": y_true is not None,
    }
    if y_true is not None:
        valid = (y_true >= 0) & (y_true < n_cls)
        cm = np.zeros((n_cls, n_cls), dtype=int)
        for t, p in zip(y_true[valid], y_pred[valid]):
            cm[t, p] += 1
        out["accuracy"] = float((y_true[valid] == y_pred[valid]).mean()) if valid.any() else None
        out["confusion_matrix"] = cm.tolist()
        out["true_distribution"] = {
            class_names[c]: int((y_true == c).sum()) for c in range(n_cls)
        }
        recall = {}
        for c in range(n_cls):
            row = cm[c].sum()
            recall[class_names[c]] = float(cm[c, c] / row) if row else None
        out["per_class_recall"] = recall

        if jsr_db is not None and len(jsr_db) == len(y_pred):
            by_jsr = {}
            for v in sorted(set(jsr_db.tolist()), key=lambda a: (np.isfinite(a), a)):
                mask = (jsr_db == v) & valid if np.isfinite(v) else ~np.isfinite(jsr_db) & valid
                if mask.any():
                    by_jsr[jsr_label(v)] = {
                        "n": int(mask.sum()),
                        "accuracy": float((y_true[mask] == y_pred[mask]).mean()),
                    }
            out["accuracy_by_jsr"] = by_jsr
    return out


def select_drilldown(probs: np.ndarray, y_true=None, max_n: int = 6) -> list[int]:
    """
    Default drilldown samples: the most confident sample of each predicted
    class, then misclassified samples (least confident first), capped at max_n.
    """
    y_pred = probs.argmax(1)
    conf = probs.max(1)
    chosen = []
    for c in np.unique(y_pred):
        idx = np.where(y_pred == c)[0]
        chosen.append(int(idx[np.argmax(conf[idx])]))
    if y_true is not None:
        wrong = np.where(y_true != y_pred)[0]
        for i in wrong[np.argsort(conf[wrong])]:
            if int(i) not in chosen:
                chosen.append(int(i))
    return chosen[:max_n]
