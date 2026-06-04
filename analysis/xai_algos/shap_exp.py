# analysis/xai_algos/shap_exp.py
import shap
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    AdaBoostClassifier,
    AdaBoostRegressor,
)
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)
from .base_explainer import BaseExplainer

_TREE_TYPES = (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    AdaBoostClassifier,
    AdaBoostRegressor,
)
_LINEAR_TYPES = (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet,
)

try:
    from xgboost import XGBClassifier, XGBRegressor

    _TREE_TYPES = _TREE_TYPES + (XGBClassifier, XGBRegressor)
except ImportError:
    pass

try:
    from lightgbm import LGBMClassifier, LGBMRegressor

    _TREE_TYPES = _TREE_TYPES + (LGBMClassifier, LGBMRegressor)
except ImportError:
    pass


def _unwrap_pipeline(model):
    """Return (inner_estimator, preprocessor_or_None)."""
    try:
        from sklearn.pipeline import Pipeline

        if isinstance(model, Pipeline):
            inner = model.steps[-1][1]
            preprocessor = Pipeline(model.steps[:-1]) if len(model.steps) > 1 else None
            return inner, preprocessor
    except ImportError:
        pass
    return model, None


def _make_explainer(model, bg_data, predict_fn, is_classifier):
    """Select the fastest SHAP explainer correct for this model type."""
    inner, preprocessor = _unwrap_pipeline(model)

    if isinstance(inner, _TREE_TYPES):
        if preprocessor is not None:
            try:
                transformed_bg = preprocessor.transform(bg_data)
                if is_classifier:
                    return (
                        shap.TreeExplainer(
                            inner, transformed_bg, model_output="probability"
                        ),
                        preprocessor,
                    )
                return shap.TreeExplainer(inner, transformed_bg), preprocessor
            except Exception:
                pass
        if is_classifier:
            return shap.KernelExplainer(predict_fn, bg_data), None
        return shap.TreeExplainer(inner), None

    if isinstance(inner, _LINEAR_TYPES):
        if is_classifier:
            return shap.KernelExplainer(predict_fn, bg_data), None
        return shap.LinearExplainer(model, bg_data), None

    return shap.KernelExplainer(predict_fn, bg_data), None


class ShapExplainer(BaseExplainer):
    def explain(self, output_dir, report_id):
        def predict_fn(data):
            if self.is_nn:
                out = self.model.predict(data, verbose=0)
            elif self.is_classifier:
                out = self.model.predict_proba(data)
            else:
                out = self.model.predict(data)
            out = np.asarray(out)
            if out.ndim == 2 and out.shape[1] == 1:
                out = out.ravel()
            return out

        bg_data = self.data_context["encoded_bg_df"].values
        explainer, preprocessor = _make_explainer(
            self.model, bg_data, predict_fn, self.is_classifier
        )

        input_values = self.data_context["encoded_input_df"].values
        if preprocessor is not None:
            input_values = preprocessor.transform(input_values)

        try:
            shap_values = explainer.shap_values(input_values, check_additivity=False)
        except TypeError:
            shap_values = explainer.shap_values(input_values)

        if isinstance(shap_values, list):
            cls = min(int(self.pred_val), len(shap_values) - 1)
            sv = np.asarray(shap_values[cls])
            ev = explainer.expected_value
            if hasattr(ev, "__len__"):
                base_val = float(ev[cls])
            else:
                base_val = float(ev)
        else:
            sv = np.asarray(shap_values)
            if sv.ndim == 3:
                cls = min(int(self.pred_val), sv.shape[2] - 1)
                sv = sv[:, :, cls]
                ev = explainer.expected_value
                if hasattr(ev, "__len__") and len(ev) > cls:
                    base_val = float(ev[cls])
                else:
                    base_val = float(np.asarray(ev).flat[0])
            else:
                base_val = float(np.asarray(explainer.expected_value).flat[0])

        if sv.ndim == 2:
            vals = sv[0].ravel()
        else:
            vals = sv.ravel()

        feature_impacts = list(zip(self.feature_names, [float(v) for v in vals]))
        _ZERO_THRESH = 1e-6
        increasing = sorted(
            [x for x in feature_impacts if x[1] > _ZERO_THRESH],
            key=lambda x: x[1],
            reverse=True,
        )
        decreasing = sorted(
            [x for x in feature_impacts if x[1] < -_ZERO_THRESH], key=lambda x: x[1]
        )

        value_label = "probability" if self.is_classifier else "predicted value"

        top_up_text = (
            f"The most significant factor driving this {value_label} UP was "
            f"'{increasing[0][0]}' (effect: +{increasing[0][1]:.4f})."
            if increasing
            else ""
        )
        top_down_text = (
            f"Conversely, the strongest factor pushing the {value_label} DOWN was "
            f"'{decreasing[0][0]}' (effect: {decreasing[0][1]:.4f})."
            if decreasing
            else ""
        )

        predicted_val = base_val + float(sum(vals))

        narrative = (
            f"SHAP attributed the model's {value_label} of {predicted_val:.4f} "
            f"(baseline: {base_val:.4f}). {top_up_text} {top_down_text}\n"
            f"Note: SHAP and LIME use different approximation strategies and may "
            f"rank features differently; treat them as complementary views.\n\n"
            f"Complete SHAP Feature Contributions (Sorted by Absolute Impact):\n"
        )

        # Sort ALL features by absolute impact size to output everything cleanly
        all_features_sorted = sorted(
            feature_impacts, key=lambda x: abs(x[1]), reverse=True
        )
        for f, imp in all_features_sorted:
            sign = "+" if imp >= 0 else ""
            narrative += f"- {f} (Impact: {sign}{imp:.4f})\n"

        plot_path = output_dir / f"{report_id}_shap.png"
        plt.figure()
        shap.waterfall_plot(
            shap.Explanation(
                values=vals,
                base_values=base_val,
                data=input_values[0],
                feature_names=self.feature_names,
            ),
            show=False,
        )
        plt.savefig(plot_path, bbox_inches="tight")
        plt.close()

        raw_weights = {f: float(imp) for f, imp in feature_impacts}

        return {
            "narrative": narrative,
            "plots": {"shap": str(plot_path)},
            "weights": raw_weights,
        }
