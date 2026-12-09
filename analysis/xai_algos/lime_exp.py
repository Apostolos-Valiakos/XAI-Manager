# analysis/xai_algos/lime_exp.py
import lime.lime_tabular
import matplotlib.pyplot as plt
from .base_explainer import BaseExplainer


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


class LimeExplainer(BaseExplainer):
    def explain(self, output_dir, report_id):
        inner_model, preprocessor = _unwrap_pipeline(self.model)

        cat_idx = [
            self.feature_names.index(c) for c in self.data_context["cat_features"]
        ]
        mode = "classification" if self.is_classifier else "regression"

        def predict_fn(data):
            if self.is_nn:
                return inner_model.predict(data, verbose=0)
            return (
                inner_model.predict_proba(data)
                if self.is_classifier
                else inner_model.predict(data)
            )

        bg_data = self.data_context["encoded_bg_df"].values
        input_data = self.data_context["encoded_input_df"].values

        if preprocessor is not None:
            bg_data = preprocessor.transform(bg_data)
            input_data = preprocessor.transform(input_data)

            if hasattr(bg_data, "toarray"):
                bg_data = bg_data.toarray()
            if hasattr(input_data, "toarray"):
                input_data = input_data.toarray()

            # Preprocessing that changes the column count (e.g. a step that
            # appends extra model inputs) leaves no 1:1 mapping to the feature
            # names, so explain the whole pipeline in raw input space instead.
            if bg_data.shape[1] != len(self.feature_names):
                inner_model = self.model
                bg_data = self.data_context["encoded_bg_df"].values
                input_data = self.data_context["encoded_input_df"].values

        explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=bg_data,
            feature_names=self.feature_names,
            categorical_features=cat_idx,
            mode=mode,
        )

        explain_kwargs = {}
        if self.is_classifier:
            target_class = int(self.pred_val)
            explain_kwargs["labels"] = (target_class,)
        else:
            target_class = 0

        exp = explainer.explain_instance(input_data[0], predict_fn, **explain_kwargs)

        if self.is_classifier:
            weights = exp.as_list(label=target_class)
        else:
            weights = exp.as_list()

        _ZERO_THRESH = 1e-6
        positive = [(feat, w) for feat, w in weights if w > _ZERO_THRESH]
        negative = [(feat, w) for feat, w in weights if w < -_ZERO_THRESH]
        positive.sort(key=lambda x: x[1], reverse=True)
        negative.sort(key=lambda x: x[1])

        narrative = "LIME approximated the model locally around this instance.\n\n"

        # Display ALL positive pushing feature weights
        if positive:
            narrative += "Complete LIME Features Pushing Prediction Higher:\n"
            for feat, w in positive:
                narrative += f"- {feat} (weight: +{w:.4f})\n"

        # Display ALL negative pushing feature weights
        if negative:
            narrative += "\nComplete LIME Features Pushing Prediction Lower:\n"
            for feat, w in negative:
                narrative += f"- {feat} (weight: {w:.4f})\n"

        if not positive and not negative:
            narrative += "No significant feature contributions detected."

        plot_path = output_dir / f"{report_id}_lime.png"

        if self.is_classifier:
            fig = exp.as_pyplot_figure(label=target_class)
        else:
            fig = exp.as_pyplot_figure()

        fig.set_size_inches(9, 4)
        fig.savefig(plot_path, bbox_inches="tight", dpi=100)
        plt.close(fig)

        raw_weights = {feat: float(w) for feat, w in weights}
        return {
            "narrative": narrative,
            "plots": {"lime": str(plot_path)},
            "weights": raw_weights,
        }
