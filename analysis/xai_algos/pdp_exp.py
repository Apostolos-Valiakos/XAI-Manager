# analysis/xai_algos/pdp_exp.py
import numpy as np
import matplotlib.pyplot as plt
from .base_explainer import BaseExplainer


class PDPExplainer(BaseExplainer):
    """Partial Dependence Plots for the top-3 features by absolute SHAP weight."""

    def explain(self, output_dir, report_id) -> dict:
        shap_weights = self.data_context.get("shap_weights", {})
        if not shap_weights:
            return {"narrative": "PDP skipped: SHAP weights not available.", "plots": {}}

        bg_df = self.data_context["encoded_bg_df"]
        feature_names = self.data_context["feature_names"]

        # Top 3 features by absolute SHAP weight that exist in the encoded feature list
        top_features = sorted(
            [(f, abs(w)) for f, w in shap_weights.items() if f in feature_names],
            key=lambda x: x[1],
            reverse=True,
        )[:3]

        if not top_features:
            return {"narrative": "PDP skipped: no matching SHAP features found.", "plots": {}}

        n_panels = len(top_features)
        fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels, 4),
                                 constrained_layout=True)
        if n_panels == 1:
            axes = [axes]

        narrative_parts = []
        pdp_data = []
        input_row = self.data_context["encoded_input_df"].values[0].copy()

        for ax, (feat_name, _) in zip(axes, top_features):
            feat_idx = feature_names.index(feat_name)
            feat_col = bg_df.iloc[:, feat_idx].values

            p5, p95 = np.percentile(feat_col, [5, 95])
            if p5 == p95:
                p5 -= 1.0
                p95 += 1.0
            grid = np.linspace(p5, p95, 20)

            # One row per grid point; all other features stay at the actual input value
            X_grid = np.tile(input_row, (len(grid), 1))
            X_grid[:, feat_idx] = grid

            try:
                if self.is_classifier:
                    preds = self.model.predict_proba(X_grid)[:, int(self.pred_val)]
                    ylabel = f"P(class={int(self.pred_val)})"
                else:
                    preds = self.model.predict(X_grid).astype(float)
                    ylabel = "Predicted value"
            except Exception as exc:
                ax.set_title(f"PDP: {feat_name}\n(error: {exc})", fontsize=9)
                continue

            ax.plot(grid, preds, color="#FF6040", linewidth=2)
            ax.fill_between(grid, preds, alpha=0.12, color="#FF6040")
            ax.set_xlabel(feat_name, fontsize=9)
            ax.set_ylabel(ylabel, fontsize=9)
            ax.set_title(f"PDP: {feat_name}", fontsize=10)
            ax.grid(True, alpha=0.3)

            actual_val = input_row[feat_idx]
            if p5 <= actual_val <= p95:
                ax.axvline(actual_val, color="#22D3EE", linewidth=1.5, linestyle="--",
                           label=f"Input: {actual_val:.3g}")
                ax.legend(fontsize=8)

            direction = "increases" if preds[-1] > preds[0] else "decreases"
            narrative_parts.append(
                f"As '{feat_name}' increases from {p5:.3g} to {p95:.3g}, "
                f"the {ylabel} {direction} "
                f"from {preds[0]:.4f} to {preds[-1]:.4f}."
            )
            pdp_data.append({
                "feature": feat_name,
                "low": float(p5),
                "high": float(p95),
                "pred_low": float(preds[0]),
                "pred_high": float(preds[-1]),
                "ylabel": ylabel,
                "direction": direction,
                # Full curve, used for the report caption (shape / steepest section)
                "grid": [float(g) for g in grid],
                "preds": [float(p) for p in preds],
            })

        plot_path = output_dir / f"{report_id}_pdp.png"
        fig.savefig(plot_path, bbox_inches="tight", dpi=120)
        plt.close(fig)

        narrative = (
            "Partial Dependence Plots (top SHAP features):\n"
            + "\n".join(narrative_parts)
        )
        return {
            "narrative": narrative,
            "plots": {"pdp": str(plot_path)},
            "pdp_data": pdp_data,
        }
