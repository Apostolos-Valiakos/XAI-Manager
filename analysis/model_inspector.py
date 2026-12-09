import numpy as np


def _inspect_jamming_onnx(path: str, norm_path: str | None, base: dict) -> dict:
    from analysis.jamming.model import inspect_onnx
    from analysis.jamming.preprocessing import SCALAR_FEATURE_NAMES, load_norm

    try:
        sig = inspect_onnx(path)
    except Exception as e:
        return {**base, "error": f"Could not load ONNX model: {e}"}
    result = {
        **base,
        "model_type": "ONNX multi-input CNN (jamming classifier)",
        "n_features": len(SCALAR_FEATURE_NAMES),
        "feature_names": list(SCALAR_FEATURE_NAMES),
        "kind_guess": "jamming_cnn",
        "onnx_inputs": sig["inputs"],
        "onnx_outputs": sig["outputs"],
    }
    if norm_path:
        try:
            norm = load_norm(norm_path)
            result["classes"] = norm["class_names"]
            result["n_classes"] = len(norm["class_names"])
        except Exception as e:
            result["error"] = f"Normalisation file problem: {e}"
    return result


def inspect_model(path: str, norm_path: str | None = None) -> dict:
    """
    Return a summary dict for a saved sklearn, Keras or ONNX model.
    `norm_path` (jamming_cnn only) is the paired normalisation .npz, used to
    report the class names. Never raises — on failure returns
    {"error": "...", ...} so the upload always succeeds.
    """
    base = {
        "model_type": None,
        "pipeline_steps": None,
        "n_features": None,
        "feature_names": None,
        "n_classes": None,
        "classes": None,
        "n_estimators": None,
        "top_importances": [],
        "zero_importance_count": 0,
        "kind_guess": "tabular",
        "error": None,
    }

    if path.lower().endswith(".onnx"):
        return _inspect_jamming_onnx(path, norm_path, base)

    # --- Try sklearn pickle first ---
    try:
        import joblib
        model = joblib.load(path)
    except Exception:
        # --- Fall back to Keras .h5 ---
        try:
            from tensorflow.keras.models import load_model
            keras_model = load_model(path)
            n_feat = None
            try:
                n_feat = keras_model.input_shape[-1]
            except Exception:
                pass
            return {**base, "model_type": "Keras/TensorFlow", "n_features": n_feat}
        except Exception as e:
            return {**base, "error": str(e)}

    # --- Raw embeddings matrix (code-vulnerability reference set), not an estimator ---
    if isinstance(model, np.ndarray):
        return {
            **base,
            "model_type": "Embeddings matrix (no .predict — code-vulnerability k-NN reference)",
            "n_features": int(model.shape[1]) if model.ndim == 2 else None,
            "kind_guess": "code_vulnerability",
            "embedding_rows": int(model.shape[0]) if model.ndim >= 1 else None,
        }

    # --- Unwrap Pipeline ---
    try:
        from sklearn.pipeline import Pipeline
        if isinstance(model, Pipeline):
            base["pipeline_steps"] = [s[0] for s in model.steps]
            estimator = model.steps[-1][1]
            first_step = model.steps[0][1]
        else:
            estimator = model
            first_step = model
    except ImportError:
        estimator = model
        first_step = model

    base["model_type"] = type(estimator).__name__
    base["n_features"] = getattr(estimator, "n_features_in_", None)

    # Feature names: try final estimator first, then pipeline input step
    names = getattr(estimator, "feature_names_in_", None)
    if names is None and first_step is not estimator:
        names = getattr(first_step, "feature_names_in_", None)
        if names is not None:
            base["n_features"] = len(names)
    if names is not None:
        base["feature_names"] = list(names)

    # Classes
    classes = getattr(estimator, "classes_", None)
    if classes is not None:
        base["n_classes"] = int(getattr(estimator, "n_classes_", len(classes)))
        base["classes"] = [int(c) if hasattr(c, "item") else c for c in classes]

    # Estimator count (ensemble models)
    n_est = getattr(estimator, "n_estimators", None)
    if n_est is not None:
        base["n_estimators"] = int(n_est)

    # Feature importances
    importances = getattr(estimator, "feature_importances_", None)
    if importances is not None:
        sorted_idx = np.argsort(importances)[::-1]
        feat_names = base["feature_names"]
        base["top_importances"] = [
            {
                "index": int(idx),
                "name": feat_names[idx] if feat_names else None,
                "importance": float(importances[idx]),
            }
            for idx in sorted_idx[:20]
        ]
        base["zero_importance_count"] = int(np.sum(importances == 0))

    return base
