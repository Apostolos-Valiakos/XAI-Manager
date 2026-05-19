import numpy as np
from .base_explainer import BaseExplainer


class IntegratedGradientsExplainer(BaseExplainer):
    def explain(self, output_dir, report_id):
        if not self.is_nn:
            return {
                "narrative": "Integrated Gradients skipped: Model must be a differentiable Neural Network (.h5)."
            }

        try:
            import tensorflow as tf
        except ImportError:
            return {"narrative": "Integrated Gradients unavailable: TensorFlow not installed."}

        inp = self.data_context["encoded_input_df"].values.astype("float32")  # (1, n_features)
        inp_tensor = tf.constant(inp)
        baseline = tf.zeros_like(inp_tensor)

        steps = 50
        alphas = tf.linspace(0.0, 1.0, steps + 1)
        interpolated = baseline + alphas[:, None] * (inp_tensor - baseline)  # (steps+1, n_features)

        with tf.GradientTape() as tape:
            tape.watch(interpolated)
            preds = self.model(interpolated, training=False)
            if self.is_classifier:
                pred_class = int(tf.argmax(preds[0]))
                target = preds[:, pred_class]
            else:
                target = tf.squeeze(preds, axis=1)

        grads = tape.gradient(target, interpolated)          # (steps+1, n_features)
        avg_grads = (grads[:-1] + grads[1:]) / 2.0          # trapezoidal rule
        avg_grads = tf.reduce_mean(avg_grads, axis=0)        # (n_features,)
        attrs = ((inp_tensor - baseline) * avg_grads).numpy().flatten()

        top_idx = int(np.abs(attrs).argmax())
        top_feat = self.feature_names[top_idx]
        direction = "positively" if attrs[top_idx] > 0 else "negatively"

        return {
            "narrative": (
                f"Integrated Gradients traced attribution paths from a zero baseline. "
                f"The feature with the highest gradient contribution was '{top_feat}', "
                f"which {direction} influenced the prediction."
            )
        }
