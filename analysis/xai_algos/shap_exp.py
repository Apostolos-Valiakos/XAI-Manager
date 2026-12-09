# analysis/xai_algos/shap_exp.py
import os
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
        sorted_impacts = sorted(feature_impacts, key=lambda x: abs(x[1]), reverse=True)[:15]
        feat_labels = [f for f, _ in sorted_impacts]
        impact_vals = [v for _, v in sorted_impacts]
        colors = ["#e74c3c" if v >= 0 else "#3498db" for v in impact_vals]

        fig, ax = plt.subplots(figsize=(9, max(4, len(sorted_impacts) * 0.45 + 1.5)))
        ax.barh(range(len(sorted_impacts)), impact_vals, color=colors,
                edgecolor="white", height=0.65)
        ax.set_yticks(range(len(sorted_impacts)))
        ax.set_yticklabels(feat_labels, fontsize=9)
        ax.invert_yaxis()
        ax.axvline(0, color="black", linewidth=0.8)
        x_range = max(abs(v) for v in impact_vals) if impact_vals else 1
        offset = x_range * 0.02
        for i, val in enumerate(impact_vals):
            label = f"+{val:.4f}" if val >= 0 else f"{val:.4f}"
            ha = "left" if val >= 0 else "right"
            ax.text(val + (offset if val >= 0 else -offset), i,
                    label, va="center", ha=ha, fontsize=8)
        ax.set_xlabel("SHAP value (contribution to model output)", fontsize=9)
        ax.set_title(
            f"SHAP Feature Contributions  |  baseline: {base_val:.4f}",
            fontsize=10, pad=10,
        )
        ax.margins(x=0.18)
        fig.tight_layout()
        fig.savefig(plot_path, bbox_inches="tight", dpi=120)
        plt.close(fig)

        raw_weights = {f: float(imp) for f, imp in feature_impacts}
        # Store for downstream consumers (PDP explainer, consistency check)
        self.data_context["shap_weights"] = raw_weights

        # --- Bootstrap uncertainty (TreeExplainer only; KernelExplainer is too slow) ---
        _N_BOOTSTRAP = int(os.getenv("SHAP_BOOTSTRAP_N", "20"))
        shap_std_dict = {}
        if _N_BOOTSTRAP > 0 and isinstance(explainer, shap.TreeExplainer):
            rng = np.random.default_rng(42)
            boot_vals = []
            for _ in range(_N_BOOTSTRAP):
                noise = rng.normal(0, 0.02 * (np.abs(input_values) + 1e-9))
                perturbed = input_values + noise
                try:
                    bsv = explainer.shap_values(perturbed, check_additivity=False)
                except TypeError:
                    bsv = explainer.shap_values(perturbed)
                if isinstance(bsv, list):
                    b_cls = min(int(self.pred_val), len(bsv) - 1)
                    bsv = np.asarray(bsv[b_cls])
                else:
                    bsv = np.asarray(bsv)
                    if bsv.ndim == 3:
                        b_cls = min(int(self.pred_val), bsv.shape[2] - 1)
                        bsv = bsv[:, :, b_cls]
                bsv = bsv[0].ravel() if bsv.ndim == 2 else bsv.ravel()
                boot_vals.append(bsv)
            if boot_vals:
                std_arr = np.std(boot_vals, axis=0)
                shap_std_dict = {
                    f: float(s) for f, s in zip(self.feature_names, std_arr)
                }

        # Add error bars for the top features if bootstrap ran
        if shap_std_dict:
            sorted_stds = [shap_std_dict.get(f, 0.0) for f, _ in sorted_impacts]
            # Redraw bar chart with error bars
            fig2, ax2 = plt.subplots(
                figsize=(9, max(4, len(sorted_impacts) * 0.45 + 1.5))
            )
            ax2.barh(range(len(sorted_impacts)), impact_vals, xerr=sorted_stds,
                     color=colors, edgecolor="white", height=0.65,
                     error_kw={"ecolor": "gray", "capsize": 3, "linewidth": 0.8})
            ax2.set_yticks(range(len(sorted_impacts)))
            ax2.set_yticklabels(feat_labels, fontsize=9)
            ax2.invert_yaxis()
            ax2.axvline(0, color="black", linewidth=0.8)
            for i, val in enumerate(impact_vals):
                label = f"+{val:.4f}" if val >= 0 else f"{val:.4f}"
                ha = "left" if val >= 0 else "right"
                ax2.text(val + (offset if val >= 0 else -offset), i,
                         label, va="center", ha=ha, fontsize=8)
            ax2.set_xlabel("SHAP value (contribution to model output)", fontsize=9)
            ax2.set_title(
                f"SHAP Feature Contributions  |  baseline: {base_val:.4f}  "
                f"|  ±bootstrap (N={_N_BOOTSTRAP})",
                fontsize=10, pad=10,
            )
            ax2.margins(x=0.18)
            fig2.tight_layout()
            fig2.savefig(plot_path, bbox_inches="tight", dpi=120)
            plt.close(fig2)
            plt.close(fig)

        return {
            "narrative": narrative,
            "plots": {"shap": str(plot_path)},
            "weights": raw_weights,
            "shap_uncertainty": shap_std_dict,
            "base_value": float(base_val),
            "output_value": float(predicted_val),
        }
