# analysis/jamming/preprocessing.py
"""
Loading and preprocessing for the jamming CNN.

Mirrors models/Marcele/onnx_classifier_example.py exactly — the feature
extraction must match what the network was trained on, so any change here
must be checked against the model owner's reference implementation (the
sample_input.npz `expected_probs` array is the regression oracle).
"""
from pathlib import Path

import numpy as np

# Network input names, in the order the scalar feature groups are concatenated
# for SHAP. Must match the ONNX graph's input names.
IMAGE_INPUT = "image_input"
SCALAR_GROUPS = ("chs", "energies", "dispersion")
SCALAR_INPUTS = tuple(f"{g}_input" for g in SCALAR_GROUPS)
ALL_INPUTS = (IMAGE_INPUT,) + SCALAR_INPUTS

# Human-readable names of the 8 scalar features, grouped as above.
SCALAR_FEATURE_NAMES = [
    "comb_hole_snr_db",
    "log10_e_empty_pilot",
    "log10_e_empty_ref",
    "log10_e_active_pilot",
    "log10_e_data",
    "freq_dispersion",
    "time_dispersion",
    "centroid_drift_r2",
]
_GROUP_SIZES = {"chs": 1, "energies": 4, "dispersion": 3}

REQUIRED_NORM_KEYS = (
    "mu_img", "std_img", "class_names",
    "comb_symbols", "pilot_symbols", "data_symbols",
    "mu_chs", "std_chs", "mu_energies", "std_energies",
    "mu_dispersion", "std_dispersion",
)

GRID_SHAPE = (14, 288, 2)  # [symbol, subcarrier, I/Q]


def load_norm(path: str) -> dict:
    """Load the normalisation .npz into a plain dict; raises ValueError if incomplete."""
    with np.load(path, allow_pickle=False) as f:
        missing = [k for k in REQUIRED_NORM_KEYS if k not in f.files]
        if missing:
            raise ValueError(
                f"Normalisation file is missing required arrays: {', '.join(missing)}"
            )
        norm = {k: f[k] for k in f.files}
    norm["class_names"] = [str(c) for c in norm["class_names"]]
    if "grid_shape" in norm:
        gs = tuple(int(v) for v in np.asarray(norm["grid_shape"]).ravel())
        if gs != GRID_SHAPE:
            raise ValueError(f"Unsupported grid_shape {gs}; expected {GRID_SHAPE}")
    return norm


def raw_features(x: np.ndarray, norm: dict) -> dict:
    """x: [N, 14, 288, 2] raw grids -> dict of raw (unnormalised) scalar feature groups."""
    comb = norm["comb_symbols"]
    pilots = norm["pilot_symbols"]
    data_syms = norm["data_symbols"]
    ref = np.setdiff1d(comb, pilots)

    p = (x ** 2).sum(-1)
    p = p / (p.mean(axis=(1, 2), keepdims=True) + 1e-12)
    active, empty = slice(0, None, 2), slice(1, None, 2)

    e_empty_pilot = p[:, pilots][:, :, empty].mean(axis=(1, 2))
    e_active_pilot = p[:, pilots][:, :, active].mean(axis=(1, 2))
    e_empty_ref = p[:, ref][:, :, empty].mean(axis=(1, 2))
    p_data = p[:, data_syms]
    e_data = p_data.mean(axis=(1, 2))

    chs = 10 * np.log10(np.clip(e_active_pilot - e_empty_pilot, 1e-9, None)
                        / (e_empty_pilot + 1e-12))
    chs = np.clip(chs, -40.0, None)

    n_blk = p_data.shape[2] // 12  # power per PRB
    p_blk = p_data[:, :, :n_blk * 12].reshape(len(p), len(data_syms), n_blk, 12).mean(-1)
    freq_disp = (p_blk.std(axis=2) / (p_blk.mean(axis=2) + 1e-12)).mean(axis=1)
    p_sym = p.mean(axis=2)
    time_disp = p_sym.std(axis=1) / (p_sym.mean(axis=1) + 1e-12)

    # R^2 of the spectral centroid vs symbol index: a sweep moves linearly
    centroid = (p_blk * np.arange(n_blk)).sum(2) / (p_blk.sum(2) + 1e-12)
    t_c = np.arange(centroid.shape[1]) - (centroid.shape[1] - 1) / 2
    c_c = centroid - centroid.mean(axis=1, keepdims=True)
    drift = (c_c * t_c).sum(1) ** 2 / ((t_c ** 2).sum() * (c_c ** 2).sum(1) + 1e-12)

    energies = np.log10(np.clip(np.stack(
        [e_empty_pilot, e_empty_ref, e_active_pilot, e_data], -1), 1e-9, None))
    return {
        "chs": chs[:, None],
        "energies": energies,
        "dispersion": np.stack([freq_disp, time_disp, drift], -1),
    }


def build_inputs(x: np.ndarray, norm: dict) -> dict:
    """Raw grids [N, 14, 288, 2] -> dict of normalised network inputs."""
    feats = raw_features(x, norm)
    inputs = {IMAGE_INPUT: ((x - norm["mu_img"]) / norm["std_img"]).astype(np.float32)}
    for k, v in feats.items():
        inputs[f"{k}_input"] = ((v - norm[f"mu_{k}"]) / norm[f"std_{k}"]).astype(np.float32)
    return inputs


def scalars_to_matrix(inputs: dict) -> np.ndarray:
    """Concatenate the three normalised scalar inputs into one [N, 8] matrix."""
    return np.concatenate([inputs[k] for k in SCALAR_INPUTS], axis=1).astype(np.float32)


def matrix_to_scalars(z: np.ndarray) -> dict:
    """Inverse of scalars_to_matrix: [N, 8] -> {chs_input, energies_input, dispersion_input}."""
    out, i = {}, 0
    for g in SCALAR_GROUPS:
        n = _GROUP_SIZES[g]
        out[f"{g}_input"] = np.ascontiguousarray(z[:, i:i + n], dtype=np.float32)
        i += n
    return out


def denormalise_scalars(z: np.ndarray, norm: dict) -> np.ndarray:
    """[N, 8] normalised scalar matrix -> raw physical feature values."""
    mu = np.concatenate([np.ravel(norm[f"mu_{g}"]) for g in SCALAR_GROUPS])
    std = np.concatenate([np.ravel(norm[f"std_{g}"]) for g in SCALAR_GROUPS])
    return z * std + mu


def _to_grid_layout(x: np.ndarray) -> np.ndarray:
    """Accept [N, 14, 288, 2] or the MATLAB-export layout [N, 2, 288, 14]."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 3:
        x = x[None]
    if x.ndim != 4:
        raise ValueError(f"Grid array must be 4-D, got shape {x.shape}")
    if x.shape[1:] == GRID_SHAPE:
        return x
    if x.shape[1:] == (2, 288, 14):
        return np.transpose(x, (0, 3, 2, 1))
    raise ValueError(
        f"Unsupported grid shape {x.shape}; expected [N, 14, 288, 2] or [N, 2, 288, 14]"
    )


def _labels(y, label_base: int, n: int):
    if y is None:
        return None
    y = np.asarray(y).ravel().astype(int) - int(label_base)
    if len(y) != n:
        raise ValueError(f"Label count {len(y)} does not match sample count {n}")
    return y


def load_input_file(path: str, norm: dict) -> dict:
    """
    Load a grid file and return:
      {"inputs": {...normalised network inputs...}, "y_true": array|None,
       "jsr_db": array|None, "n": int, "source_format": str}

    Supported formats:
      * .h5  — MATLAB-style capture: X [N, 2, 288, 14], optional Y, JSR, META/labelBase
      * .npz — raw grids under key X (either layout), optional Y / JSR / labelBase
      * .npz — preprocessed: image_input/chs_input/energies_input/dispersion_input
               already normalised (e.g. sample_input.npz), optional true_label / jsr_db
    """
    ext = Path(path).suffix.lower()
    y = jsr = None
    label_base = 0

    if ext == ".h5":
        import h5py

        with h5py.File(path, "r") as f:
            if "X" not in f:
                raise ValueError("HDF5 input must contain a dataset named 'X'")
            x = f["X"][()]
            if "META" in f and "labelBase" in f["META"]:
                label_base = int(np.asarray(f["META"]["labelBase"]).ravel()[0])
            if "Y" in f:
                y = f["Y"][()]
            if "JSR" in f:
                jsr = f["JSR"][()]
        source_format = "h5_raw"

    elif ext == ".npz":
        with np.load(path, allow_pickle=False) as f:
            keys = set(f.files)
            if set(ALL_INPUTS) <= keys:
                inputs = {k: np.asarray(f[k], dtype=np.float32) for k in ALL_INPUTS}
                n = inputs[IMAGE_INPUT].shape[0]
                if inputs[IMAGE_INPUT].shape[1:] != GRID_SHAPE:
                    raise ValueError(
                        f"image_input must be [N, 14, 288, 2], got {inputs[IMAGE_INPUT].shape}"
                    )
                for k in SCALAR_INPUTS:
                    if inputs[k].shape[0] != n:
                        raise ValueError(f"{k} has {inputs[k].shape[0]} rows, expected {n}")
                y_raw = f["true_label"] if "true_label" in keys else (f["Y"] if "Y" in keys else None)
                jsr_raw = f["jsr_db"] if "jsr_db" in keys else (f["JSR"] if "JSR" in keys else None)
                return {
                    "inputs": inputs,
                    "y_true": _labels(y_raw, 0, n),
                    "jsr_db": None if jsr_raw is None else np.asarray(jsr_raw, dtype=float).ravel(),
                    "n": n,
                    "source_format": "npz_preprocessed",
                }
            grid_key = next((k for k in ("X", "x", "grids") if k in keys), None)
            if grid_key is None:
                raise ValueError(
                    "NPZ input must contain either raw grids under 'X' or the four "
                    "preprocessed arrays image_input/chs_input/energies_input/dispersion_input"
                )
            x = f[grid_key]
            y = f["Y"] if "Y" in keys else (f["true_label"] if "true_label" in keys else None)
            jsr = f["JSR"] if "JSR" in keys else (f["jsr_db"] if "jsr_db" in keys else None)
            if "labelBase" in keys:
                label_base = int(np.asarray(f["labelBase"]).ravel()[0])
        source_format = "npz_raw"

    else:
        raise ValueError("Input file must be .h5 or .npz")

    x = _to_grid_layout(x)
    n = x.shape[0]
    if n == 0:
        raise ValueError("Input file contains no grids")
    return {
        "inputs": build_inputs(x, norm),
        "y_true": _labels(y, label_base, n),
        "jsr_db": None if jsr is None else np.asarray(jsr, dtype=float).ravel(),
        "n": n,
        "source_format": source_format,
    }
