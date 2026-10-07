import numpy as np


def inspect_model(path: str) -> dict:
    """
    Return a summary dict for a saved sklearn or Keras model.
    Never raises — on failure returns {"error": "...", ...} so the upload always succeeds.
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
