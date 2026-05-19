# analysis/xai_algos/lime_exp.py
import lime.lime_tabular
import matplotlib.pyplot as plt
from .base_explainer import BaseExplainer


class LimeExplainer(BaseExplainer):
    def explain(self, output_dir, report_id):
        cat_idx = [
            self.feature_names.index(c) for c in self.data_context["cat_features"]
        ]
        mode = "classification" if self.is_classifier else "regression"

        def predict_fn(data):
            if self.is_nn:
                return self.model.predict(data, verbose=0)
            return (
                self.model.predict_proba(data)
                if self.is_classifier
                else self.model.predict(data)
            )

        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=self.data_context["encoded_bg_df"].values,
            feature_names=self.feature_names,
            categorical_features=cat_idx,
            mode=mode,
        )

        exp = explainer.explain_instance(
            self.data_context["encoded_input_df"].iloc[0].values, predict_fn
        )

        # Build a dynamic narrative from the actual computed weights
        weights = exp.as_list()
        _ZERO_THRESH = 1e-6
        positive = [(feat, w) for feat, w in weights if w > _ZERO_THRESH]
        negative = [(feat, w) for feat, w in weights if w < -_ZERO_THRESH]
        positive.sort(key=lambda x: x[1], reverse=True)
        negative.sort(key=lambda x: x[1])

        narrative = "LIME approximated the model locally around this instance:\n"
        if positive:
            narrative += "Features pushing prediction higher:\n"
            for feat, w in positive[:3]:
                narrative += f"- {feat} (weight: +{w:.4f})\n"
        if negative:
            narrative += "Features pushing prediction lower:\n"
            for feat, w in negative[:3]:
                narrative += f"- {feat} (weight: {w:.4f})\n"
        if not positive and not negative:
            narrative += "No significant feature contributions detected."

        plot_path = output_dir / f"{report_id}_lime.png"
        fig = exp.as_pyplot_figure()
        fig.set_size_inches(9, 4)
        fig.savefig(plot_path, bbox_inches="tight", dpi=100)
        plt.close(fig)

        return {
            "narrative": narrative,
            "plots": {"lime": str(plot_path)},
        }
