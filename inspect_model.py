"""
Quick model inspection script.
Run: python inspect_model.py path/to/model.pkl
"""
import sys
import joblib
import numpy as np


def inspect(path: str):
    model = joblib.load(path)

    # Unwrap Pipeline if needed
    from sklearn.pipeline import Pipeline
    steps = model.steps if isinstance(model, Pipeline) else [("model", model)]
    estimator = steps[-1][1]

    print(f"\n=== Model: {type(estimator).__name__} ===")
    print(f"Expected feature count : {getattr(estimator, 'n_features_in_', 'unknown')}")

    names = getattr(estimator, "feature_names_in_", None)
    if names is not None:
        print(f"Feature names stored   : YES ({len(names)})")
        print("\nAll feature names:")
        for i, n in enumerate(names):
            print(f"  [{i:3d}] {n}")
    else:
        print("Feature names stored   : NO (model was fit with a numpy array)")

    # Pipeline steps (preprocessors may carry feature names)
    if isinstance(model, Pipeline):
        print(f"\nPipeline steps: {[s[0] for s in model.steps]}")
        for step_name, step_obj in model.steps[:-1]:
            step_names = getattr(step_obj, "feature_names_in_", None)
            out_names  = getattr(step_obj, "get_feature_names_out", None)
            if step_names is not None:
                print(f"  [{step_name}] input features ({len(step_names)}): {list(step_names)}")
            if out_names is not None:
                try:
                    print(f"  [{step_name}] output features: {list(step_obj.get_feature_names_out())}")
                except Exception:
                    pass

    # Feature importances by index (useful even without names)
    importances = getattr(estimator, "feature_importances_", None)
    if importances is not None:
        sorted_idx = np.argsort(importances)[::-1]
        print(f"\nTop-20 feature importances (by index):")
        for rank, idx in enumerate(sorted_idx[:20]):
            bar = "#" * int(importances[idx] * 200)
            print(f"  [{idx:3d}] {importances[idx]:.5f}  {bar}")

        zero_imp = np.where(importances == 0)[0]
        if len(zero_imp):
            print(f"\nFeature indices with zero importance ({len(zero_imp)}): {list(zero_imp)}")

    # Other useful attributes
    for attr in ["classes_", "n_classes_", "n_estimators", "max_depth",
                 "n_outputs_", "oob_score_"]:
        val = getattr(estimator, attr, None)
        if val is not None:
            print(f"{attr:30s}: {val}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python inspect_model.py path/to/model.pkl")
        sys.exit(1)
    inspect(sys.argv[1])
