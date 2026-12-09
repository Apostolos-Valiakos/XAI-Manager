# analysis/xai_algos/dice_exp.py
import dice_ml
import numpy as np
from .base_explainer import BaseExplainer


def _float_precisions(df, cols, cap: int = 6) -> dict:
    """
    Decimal precision per float column, for dice_ml.Data.

    dice_ml guesses it itself via str(mode).split('.')[1] on float32 data,
    which crashes with IndexError when the mode prints in scientific notation
    without a '.', e.g. np.float32(2e+06) -> '2e+06' (seen on network-flow
    rate columns such as 'Flow Pkts/s').
    """
    out = {}
    for c in cols:
        if df[c].dtype.kind == "f":
            text = np.format_float_positional(float(df[c].mode().iloc[0]), trim="-")
            out[c] = min(len(text.split(".")[1]) if "." in text else 0, cap)
    return out


class DiceExplainer(BaseExplainer):
    def explain(self, output_dir, report_id):
        # DiCE needs real (non-synthetic) background data and a classifier
        if self.data_context.get("bg_is_synthetic", True) or not self.is_classifier:
            return {
                "narrative": "DiCE skipped: Requires real background data (CSV upload) and a classification model."
            }

        train_df = self.data_context["original_bg_df"].copy()
        train_df["target"] = 0  # Dummy outcome for DiCE initialisation
        cont_features = [
            f for f in self.feature_names if f not in self.data_context["cat_features"]
        ]

        d = dice_ml.Data(
            dataframe=train_df,
            continuous_features=cont_features,
            outcome_name="target",
            continuous_features_precision=_float_precisions(train_df, cont_features),
        )
        m = dice_ml.Model(model=self.model, backend="TF2" if self.is_nn else "sklearn")
        exp = dice_ml.Dice(d, m, method="random")

        try:
            current_pred = int(
                self.model.predict(self.data_context["encoded_input_df"].values)[0]
            )
            # Only binary-class flip supported; multiclass uses class 0 as alternate
            target_class = 1 if current_pred == 0 else 0

            dice_exp = exp.generate_counterfactuals(
                self.data_context["encoded_input_df"],
                total_CFs=2,
                desired_class=target_class,
            )
            n_found = len(dice_exp.cf_examples_list[0].final_cfs_df)
            return {
                "narrative": f"DiCE found {n_found} actionable counterfactual(s) that would change this outcome."
            }
        except Exception as e:
            return {"narrative": f"DiCE computation failed: {str(e)}"}
