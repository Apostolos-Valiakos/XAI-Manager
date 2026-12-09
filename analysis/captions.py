# analysis/captions.py
"""
Plain-language captions for every report chart.

Each caption has two parts:
  how  — fixed text explaining how to read this kind of chart;
  what — sentences filled in from this report's own numbers.

Captions are built from templates only (no LLM), so they are always present,
always consistent with the chart, and never state more than the numbers show.
All functions are pure: plain dicts/lists in, {"how": str, "what": str} out.
"""
import math

_EPS = 1e-6


def _fmt(v: float, signed: bool = True, digits: int = 3) -> str:
    return f"{v:+.{digits}f}" if signed else f"{v:.{digits}f}"


def _pct(v: float) -> str:
    """Percentage that never shows a tiny-but-nonzero probability as 0.0%."""
    if 0 < v < 0.001:
        return "<0.1%"
    if 0.999 < v < 1:
        return ">99.9%"
    return f"{v:.1%}"


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _odds_factor(log_odds_drop: float) -> str:
    """Describe a log-odds change as a multiplicative change in the odds."""
    factor = math.exp(abs(log_odds_drop))
    verb = "cuts" if log_odds_drop > 0 else "raises"
    if factor >= 100:
        return f"{verb} the odds more than 100-fold"
    return f"{verb} the odds about {factor:.1f}-fold"


# ═══════════════════════════ Tabular models ═══════════════════════════


def _target_label(is_classifier: bool, pred_val) -> str:
    if is_classifier:
        return f"the probability of the predicted class ({pred_val})"
    return "the predicted value"


def caption_tabular_shap(weights: dict, base_value, output_value, is_classifier: bool,
                         pred_val, uncertainty: dict | None = None,
                         flat_warning: bool = False) -> dict:
    target = _target_label(is_classifier, pred_val)
    how = (
        f"Each bar shows how much one feature moved {target} away from the baseline "
        "(the model's average output over the background data). Red bars push it up, "
        "blue bars push it down, and the bar length is the size of the effect. "
        "All the bars together add up to the difference between the baseline and this prediction."
    )
    if uncertainty:
        how += (" Grey error bars show how much each value changes when the input is "
                "nudged slightly; a long error bar means that value is not stable.")

    items = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)
    ups = [(f, w) for f, w in items if w > _EPS][:3]
    downs = [(f, w) for f, w in items if w < -_EPS][:2]
    parts = []
    if base_value is not None and output_value is not None:
        parts.append(f"Starting from the baseline of {base_value:.3f}, the features bring it to {output_value:.3f}.")
    if ups:
        parts.append("Pushing it up most: " + _join([f"{f} ({_fmt(w)})" for f, w in ups]) + ".")
    if downs:
        parts.append("Pushing it down most: " + _join([f"{f} ({_fmt(w)})" for f, w in downs]) + ".")
    total = sum(abs(w) for _, w in items)
    if total > _EPS and len(items) > 3:
        lead = abs(items[0][1]) / total
        if lead > 0.95:
            parts.append(f"{items[0][0]} alone accounts for nearly all of the effect.")
        else:
            share = sum(abs(w) for _, w in items[:3]) / total
            parts.append(f"The top three features account for {share:.0%} of the total effect.")
    if not ups and not downs:
        parts.append("No feature had a noticeable effect on this prediction.")
    if uncertainty:
        f_unc = max(uncertainty, key=uncertainty.get)
        if uncertainty[f_unc] > _EPS:
            parts.append(f"The least stable value is {f_unc} (±{uncertainty[f_unc]:.3f}).")
    if flat_warning:
        parts.append(
            "No real background CSV was supplied, so these values only reflect a narrow "
            "neighbourhood around this input."
        )
    return {"how": how, "what": " ".join(parts)}


def caption_tabular_lime(weights: dict, is_classifier: bool, pred_val,
                         consistency: dict | None = None,
                         shap_weights: dict | None = None) -> dict:
    target = _target_label(is_classifier, pred_val)
    how = (
        "LIME fits a simple linear model around this one input. Each bar is a condition on "
        "a feature's value (for example \"WI > 30\") with its weight on "
        f"{target}: green bars support it, red bars work against it. The weights describe "
        "this input's neighbourhood only, not how the model behaves everywhere."
    )
    items = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)
    pos = [(c, w) for c, w in items if w > _EPS]
    neg = [(c, w) for c, w in items if w < -_EPS]
    parts = []
    if pos:
        parts.append(f"Strongest supporting condition: \"{pos[0][0]}\" ({_fmt(pos[0][1])}).")
    if neg:
        parts.append(f"Strongest opposing condition: \"{neg[0][0]}\" ({_fmt(neg[0][1])}).")
    if pos or neg:
        parts.append(f"{len(pos)} condition(s) support the prediction and {len(neg)} oppose it.")
    else:
        parts.append("No condition had a noticeable weight for this input.")
    if consistency:
        n = len(consistency.get("shap_top", [])) or 5
        nonzero = None
        if shap_weights is not None:
            nonzero = sum(1 for v in shap_weights.values() if abs(v) > _EPS)
        if nonzero is not None and nonzero < n:
            # The rest of SHAP's "top n" are zero-valued ties in arbitrary order,
            # so an overlap score against LIME would be noise.
            parts.append(
                f"SHAP gives a non-zero value to only {nonzero} feature(s), so a top-{n} "
                "agreement score with LIME is not meaningful here."
            )
        else:
            agree = round(consistency.get("consistency_score", 0) * n)
            line = f"SHAP and LIME agree on {agree} of their top {n} features"
            dis = consistency.get("disagreements") or []
            line += f"; ranked highly by SHAP but not by LIME: {_join(dis)}." if dis else "."
            if agree <= n // 2:
                line += " Low agreement means the explanation is sensitive to the method, so read both with care."
            parts.append(line)
    return {"how": how, "what": " ".join(parts)}


def _describe_curve(grid: list[float], preds: list[float]) -> str:
    lo, hi = min(preds), max(preds)
    if hi - lo < 0.01 * max(1.0, abs(hi)):
        return f"barely changes (stays near {preds[0]:.3f})"
    diffs = [b - a for a, b in zip(preds, preds[1:])]
    if all(d >= -_EPS for d in diffs):
        shape = "rises"
    elif all(d <= _EPS for d in diffs):
        shape = "falls"
    else:
        shape = "goes up and down"
    steep = max(range(len(diffs)), key=lambda i: abs(diffs[i]))
    return (
        f"{shape} from {preds[0]:.3f} to {preds[-1]:.3f} "
        f"(range {lo:.3f}–{hi:.3f}; steepest change between {grid[steep]:.3g} and {grid[steep + 1]:.3g})"
    )


def caption_tabular_pdp(pdp_data: list[dict]) -> dict:
    how = (
        "Each panel changes one feature across its typical range (5th–95th percentile of "
        "the background data) while keeping every other feature at this input's value, and "
        "plots the model's output. The dashed line marks this input's actual value. A flat "
        "line means the model is not sensitive to that feature around this input; a steep "
        "section shows where a small change would move the prediction most."
    )
    parts = []
    for d in pdp_data:
        if d.get("grid") and d.get("preds"):
            desc = _describe_curve(d["grid"], d["preds"])
        else:
            desc = f"{d.get('direction', 'changes')} from {d['pred_low']:.3f} to {d['pred_high']:.3f}"
        parts.append(f"{d['feature']}: {d.get('ylabel', 'the output')} {desc}.")
    return {"how": how, "what": " ".join(parts) or "No partial dependence data was produced."}


def build_tabular_captions(plots: dict, *, shap_weights=None, shap_base=None, shap_output=None,
                           shap_uncertainty=None, lime_weights=None, pdp_data=None,
                           consistency=None, is_classifier=True, pred_val=None,
                           flat_warning=False) -> dict:
    """Captions keyed like the `plots` dict ("shap", "lime", "pdp")."""
    caps = {}
    if "shap" in plots and shap_weights:
        caps["shap"] = caption_tabular_shap(shap_weights, shap_base, shap_output, is_classifier,
                                            pred_val, shap_uncertainty, flat_warning)
    if "lime" in plots and lime_weights is not None:
        caps["lime"] = caption_tabular_lime(lime_weights, is_classifier, pred_val, consistency,
                                            shap_weights)
    if "pdp" in plots and pdp_data:
        caps["pdp"] = caption_tabular_pdp(pdp_data)
    return caps


# ═══════════════════════════ Jamming CNN ═══════════════════════════


def caption_jam_distribution(metrics: dict, class_names: list[str]) -> dict:
    has_true = bool(metrics.get("true_distribution"))
    how = (
        "Bars count the grids per class"
        + (": grey bars are the true labels in the file, purple bars are the model's "
           "predictions. Bars of equal height mean the model predicts each class about as "
           "often as it actually occurs." if has_true else " as predicted by the model.")
    )
    pred = metrics["predicted_distribution"]
    n = metrics["n_samples"]
    parts = [f"{n} grid(s) classified: " + _join([f"{pred[c]} {c}" for c in class_names if pred.get(c)]) + "."]
    if has_true:
        true = metrics["true_distribution"]
        gaps = sorted(((pred.get(c, 0) - true.get(c, 0), c) for c in class_names), key=lambda g: -abs(g[0]))
        if gaps and gaps[0][0] != 0:
            d, c = gaps[0]
            parts.append(
                f"Biggest mismatch: '{c}' was predicted {pred.get(c, 0)} times but occurs "
                f"{true.get(c, 0)} times ({'over' if d > 0 else 'under'}-predicted by {abs(d)})."
            )
        else:
            parts.append("Predicted and true counts match for every class.")
    return {"how": how, "what": " ".join(parts)}


def caption_jam_confusion(metrics: dict, class_names: list[str]) -> dict:
    how = (
        "Rows are the true class and columns the predicted class. Numbers on the diagonal are "
        "correct predictions; any number off the diagonal is a mistake, read as \"row class "
        "was predicted as column class\"."
    )
    cm = metrics["confusion_matrix"]
    total = sum(map(sum, cm))
    correct = sum(cm[i][i] for i in range(len(cm)))
    parts = [f"Accuracy {_pct(correct / total) if total else 'n/a'} ({correct} of {total} correct)."]
    errors = sorted(
        ((cm[i][j], i, j) for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i][j]),
        reverse=True,
    )
    if errors:
        top = errors[:2]
        parts.append("Most frequent mistakes: " + _join(
            [f"'{class_names[i]}' predicted as '{class_names[j]}' ({k}×)" for k, i, j in top]) + ".")
        recall = metrics.get("per_class_recall") or {}
        weakest = min((r, c) for c, r in recall.items() if r is not None)
        parts.append(f"Weakest class: '{weakest[1]}' (recall {_pct(weakest[0])}).")
    else:
        parts.append("There are no misclassifications.")
    return {"how": how, "what": " ".join(parts)}


def caption_jam_global_shap(global_shap: dict, n_samples: int) -> dict:
    how = (
        "Each bar is the average size of one scalar feature's SHAP value for the predicted "
        f"class, over the {n_samples} sample(s) explained in detail (not the whole batch). "
        "A longer bar means more influence on the prediction. The bars do not show "
        "direction; the per-sample pages show whether a feature pushed towards or away from a class."
    )
    items = sorted(global_shap.items(), key=lambda kv: kv[1], reverse=True)
    total = sum(v for _, v in items) or 1.0
    top = items[:3]
    share = sum(v for _, v in top) / total
    what = (
        "Most influential: " + _join([f"{f} ({v:.3f})" for f, v in top])
        + f", together {share:.0%} of the total. Least influential: {items[-1][0]} ({items[-1][1]:.3f})."
    )
    return {"how": how, "what": what}


def caption_jam_sample_shap(sample: dict) -> dict:
    pred = sample["predicted_class"]
    how = (
        "Left: the model's probability for each class. Right: the exact Shapley value of each "
        f"of the 8 scalar features for '{pred}', with the grid image held fixed. Red bars "
        "push the prediction towards this class, blue bars push it away. The values add up "
        "to the predicted probability minus the baseline (the prediction when the scalar "
        "features take reference values)."
    )
    probs = sorted(sample["probabilities"].items(), key=lambda kv: kv[1], reverse=True)
    parts = [f"Predicted '{pred}' at {_pct(sample['confidence'])}"]
    if len(probs) > 1:
        parts[0] += f" (runner-up '{probs[1][0]}' at {_pct(probs[1][1])})"
    if sample.get("true_class"):
        parts[0] += (", which is correct" if sample.get("correct")
                     else f", but the true class is '{sample['true_class']}'")
    parts[0] += "."
    base = sample.get("shap_base_value")
    if base is not None:
        parts.append(f"Baseline probability {base:.3f}, raised to {sample['confidence']:.3f} by the scalar features"
                     if sample["confidence"] >= base else
                     f"Baseline probability {base:.3f}, lowered to {sample['confidence']:.3f} by the scalar features")
        parts[-1] += "."
    shap = sorted(sample["shap"].items(), key=lambda kv: kv[1], reverse=True)
    ups = [(f, v) for f, v in shap if v > _EPS][:2]
    downs = [(f, v) for f, v in reversed(shap) if v < -_EPS][:2]
    feats = sample.get("features", {})
    if ups:
        parts.append("Strongest support: " + _join(
            [f"{f} ({_fmt(v)}; value {feats.get(f, float('nan')):.3g})" for f, v in ups]) + ".")
    if downs:
        parts.append("Strongest opposition: " + _join([f"{f} ({_fmt(v)})" for f, v in downs]) + ".")
    return {"how": how, "what": " ".join(parts)}


def caption_jam_occlusion(sample: dict, pilot_symbols) -> dict:
    pilots = sorted(int(p) for p in pilot_symbols)
    how = (
        "Each cell is one OFDM symbol (row) × one PRB of 12 subcarriers (column). Its colour "
        "shows how much the model's log-odds for the predicted class drop when that patch is "
        "replaced by the training mean: red means the model relied on that region, blue means "
        "hiding it made the model more confident, white means no effect. Pilot symbols "
        f"({', '.join(map(str, pilots))}) are labelled in red. Only the grid image is "
        "occluded; the 8 scalar features stay unchanged."
    )
    occ = sample["occlusion"]
    sym = occ["symbol_importance"]
    ranked = sorted(range(len(sym)), key=lambda s: sym[s], reverse=True)
    parts = []
    support = [s for s in ranked if sym[s] > _EPS][:3]
    if support:
        parts.append("The prediction relies most on symbol(s) " + _join([str(s) for s in support])
                     + " (summed drop " + _join([f"{sym[s]:.2f}" for s in support]) + ").")
    else:
        parts.append("No region of the grid supports the prediction noticeably.")
    tp = occ["top_patches"][0] if occ.get("top_patches") else None
    if tp and tp["log_odds_drop"] > _EPS:
        parts.append(
            f"Strongest single patch: symbol {tp['symbol']}, PRB {tp['prb']}; hiding it "
            f"{_odds_factor(tp['log_odds_drop'])} (log-odds drop {tp['log_odds_drop']:.2f})."
        )
    pilot_total = sum(sym[p] for p in pilots if p < len(sym))
    if abs(pilot_total) > _EPS:
        if pilot_total > 0:
            parts.append(f"The pilot symbols support the prediction (summed drop {pilot_total:.2f}).")
        else:
            parts.append(
                f"Hiding the pilot symbols makes the model more confident (summed drop {pilot_total:.2f}): "
                "in the image, the pilot regions count against this class."
            )
    against = [s for s in reversed(ranked) if sym[s] < -_EPS][:2]
    if against:
        parts.append("Regions working against it: symbol(s) " + _join([str(s) for s in against]) + ".")
    return {"how": how, "what": " ".join(parts)}


def build_jamming_captions(metrics: dict, class_names: list[str], global_shap: dict | None,
                           samples: list[dict], pilot_symbols, plot_titles) -> dict:
    """Batch-level captions keyed by plot title; also fills sample['captions'] in place."""
    caps = {}
    if "Class Distribution" in plot_titles:
        caps["Class Distribution"] = caption_jam_distribution(metrics, class_names)
    if "Confusion Matrix" in plot_titles and metrics.get("confusion_matrix"):
        caps["Confusion Matrix"] = caption_jam_confusion(metrics, class_names)
    if global_shap and "Scalar Feature Importance (SHAP)" in plot_titles:
        caps["Scalar Feature Importance (SHAP)"] = caption_jam_global_shap(global_shap, len(samples))
    for s in samples:
        s["captions"] = {
            "shap": caption_jam_sample_shap(s),
            "occlusion": caption_jam_occlusion(s, pilot_symbols),
        }
    return caps
