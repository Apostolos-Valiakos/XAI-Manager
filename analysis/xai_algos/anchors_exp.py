try:
    from alibi.explainers import AnchorTabular
    _ALIBI_OK = True
except (ImportError, Exception):
    _ALIBI_OK = False

from .base_explainer import BaseExplainer


class AnchorsExplainer(BaseExplainer):
    def explain(self, output_dir, report_id):
        if not self.is_classifier:
            return {"narrative": "Anchors skipped: Model must be a classifier."}

        if not _ALIBI_OK:
            return {
                "narrative": (
                    "Anchors unavailable: the alibi package could not be loaded. "
                    "Install it with: pip install alibi --no-deps"
                )
            }

        try:
            return self._run_anchors()
        except Exception as exc:
            return {"narrative": f"Anchors failed at runtime: {exc}"}

    def _run_anchors(self):
        def predict_fn(data):
            if self.is_nn:
                import numpy as np
                return np.argmax(self.model.predict(data, verbose=0), axis=1)
            return self.model.predict(data)

        cat_names = {
            self.feature_names.index(k): v.classes_.tolist()
            for k, v in self.data_context["label_encoders"].items()
        }

        explainer = AnchorTabular(
            predict_fn, self.feature_names, categorical_names=cat_names
        )
        explainer.fit(self.data_context["encoded_bg_df"].values)

        explanation = explainer.explain(
            self.data_context["encoded_input_df"].iloc[0].values
        )

        if not explanation.anchor:
            return {
                "narrative": "Anchors could not identify a stable rule for this prediction."
            }

        precision = (
            float(explanation.precision)
            if hasattr(explanation.precision, "__float__")
            else float(explanation.precision[0])
        )

        return {
            "narrative": (
                f"Anchors Rule: IF {' AND '.join(explanation.anchor)} "
                f"THEN prediction remains unchanged with {precision * 100:.1f}% precision."
            )
        }
