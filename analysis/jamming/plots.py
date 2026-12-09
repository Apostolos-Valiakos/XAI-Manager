# analysis/jamming/plots.py
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_NAVY = "#440d68"
_POS = "#c0392b"   # pushes toward the predicted class
_NEG = "#2e86c1"   # pushes away from it


def _save(fig, path: Path) -> str:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)
    return str(path)


def plot_distribution(metrics: dict, class_names: list[str], path: Path) -> str:
    fig, ax = plt.subplots(figsize=(7, 3.2))
    x = np.arange(len(class_names))
    pred = [metrics["predicted_distribution"][c] for c in class_names]
    if metrics.get("true_distribution"):
        true = [metrics["true_distribution"][c] for c in class_names]
        ax.bar(x - 0.2, true, 0.4, label="true", color="#b0b7c3")
        ax.bar(x + 0.2, pred, 0.4, label="predicted", color=_NAVY)
        ax.legend(frameon=False)
    else:
        ax.bar(x, pred, 0.6, color=_NAVY)
    ax.set_xticks(x, class_names, rotation=15)
    ax.set_ylabel("samples")
    ax.set_title("Class distribution")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def plot_confusion(cm: list[list[int]], class_names: list[str], path: Path) -> str:
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    ax.imshow(cm, cmap="Purples")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    ax.set_xticks(range(len(class_names)), class_names, rotation=30, ha="right")
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix")
    return _save(fig, path)


def plot_global_shap(mean_abs: dict, path: Path, n_samples: int) -> str:
    items = sorted(mean_abs.items(), key=lambda kv: kv[1])
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh([k for k, _ in items], [v for _, v in items], color=_NAVY)
    ax.set_xlabel("mean |SHAP| on predicted-class probability")
    ax.set_title(f"Scalar feature importance (over {n_samples} explained samples)")
    ax.spines[["top", "right"]].set_visible(False)
    return _save(fig, path)


def plot_sample(sample: dict, class_names: list[str], path: Path) -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.4),
                                   gridspec_kw={"width_ratios": [1, 1.4]})
    probs = [sample["probabilities"][c] for c in class_names]
    colors = [_NAVY if c == sample["predicted_class"] else "#b0b7c3" for c in class_names]
    ax1.barh(class_names, probs, color=colors)
    ax1.set_xlim(0, 1)
    ax1.invert_yaxis()
    ax1.set_title("Class probabilities")
    ax1.spines[["top", "right"]].set_visible(False)

    shap_items = sorted(sample["shap"].items(), key=lambda kv: abs(kv[1]))
    vals = [v for _, v in shap_items]
    ax2.barh([k for k, _ in shap_items], vals, color=[_POS if v >= 0 else _NEG for v in vals])
    ax2.axvline(0, color="#666", lw=0.8)
    ax2.set_title(f"SHAP toward '{sample['predicted_class']}'")
    ax2.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Sample #{sample['index']}", fontsize=10)
    return _save(fig, path)


def plot_occlusion(occ: np.ndarray, pilot_symbols, predicted_class: str, index: int, path: Path) -> str:
    lim = float(np.abs(occ).max()) or 1e-6
    fig, ax = plt.subplots(figsize=(10, 3.6))
    im = ax.imshow(occ, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim, origin="lower")
    ax.set_xlabel("PRB (12 subcarriers each)")
    ax.set_ylabel("OFDM symbol")
    n_sym = occ.shape[0]
    ax.set_yticks(range(n_sym), [str(s) for s in range(n_sym)])
    pilots = {int(p) for p in np.ravel(pilot_symbols)}
    for s, lbl in enumerate(ax.get_yticklabels()):
        if s in pilots:
            lbl.set_color(_POS)
            lbl.set_fontweight("bold")
    ax.set_title(
        f"Sample #{index}: log-odds drop for '{predicted_class}' when a patch is occluded "
        "(pilot symbols in red)", fontsize=9,
    )
    fig.colorbar(im, ax=ax, label="log-odds drop")
    return _save(fig, path)
