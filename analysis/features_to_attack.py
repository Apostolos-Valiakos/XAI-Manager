"""
Implementation : STEP 1

Utilities for building the Features_to_attack field
from existing XAI feature importance scores.
"""

JAMMING_METHOD = "Exact Shapley values"
JAMMING_METRIC = "normalised mean |SHAP| (max = 1)"

SHAP_METHOD = "SHAP"
SHAP_METRIC = "normalised |SHAP| (max = 1)"

LIME_METHOD = "LIME (Ridge regression)"
LIME_METRIC = "normalised |LIME weight| (max = 1)"

COMBINED_METHOD = "SHAP + LIME"
COMBINED_METRIC = "mean of normalised |SHAP| and |LIME| (each max = 1)"


# Helper function for weight normalisation.
def _normalise_weights(weights: dict) -> dict:

    absolute_weights = {}

   # Calculate the absolute value of each weight.
    for feature, weight in weights.items():
        absolute_weights[feature] = abs(float(weight))

    # Find the maximum absolute weight.
    max_weight = max(absolute_weights.values(), default=0.0) # The default value prevents a ValueError if the dictionary is empty.

    # Avoid division by zero when all weights are zero
    # or the dictionary is empty.
    if max_weight == 0:
        return absolute_weights

    normalized_features = {}

    for feature, weight in absolute_weights.items():
        normalized_features[feature] = (weight / max_weight)  # The normalized weight
        # |SHAP| / max |SHAP|  or  |LIME| / max |LIME|

    return normalized_features


# Build and return the dictionary for the "features_to_attack" field.
def _build_payload(model_name, normalized_weights, metric, method):

    # Sort feature names (keys) in descending order by their normalised weights.
    sorted_keys = sorted(
        normalized_weights,
        key=lambda t: normalized_weights[t], 
        reverse=True,  # Descending order
    )

    features_dict = {}  # Build the feature dictionary in the correct order.
    for key in sorted_keys:
        features_dict[key] = normalized_weights[key]

    payload = {
        "model": model_name,
        "features": features_dict,
        "metric": metric,
        "method": method,
    }

    return payload

# Build the features_to_attack payload for Jamming Classifier models.
def build_jamming_features_to_attack(model_name, global_shap):

    if not global_shap: # Return None when no SHAP results are available.
        return None

    return _build_payload(model_name, _normalise_weights(global_shap), JAMMING_METRIC, JAMMING_METHOD)

# Build the features_to_attack payload for Tabular models.
# Handle all four combinations of SHAP and LIME availability.
def build_tabular_features_to_attack(model_name, shap_dict, lime_dict):

    # Case 1: Neither SHAP nor LIME results are available.
    if not shap_dict and not lime_dict:
        return None

    # Case 2: Only SHAP results are available.
    elif not lime_dict:
        return _build_payload(model_name, _normalise_weights(shap_dict), SHAP_METRIC, SHAP_METHOD)

    # Case 3: Only LIME results are available.
    elif not shap_dict:
        return _build_payload(model_name, _normalise_weights(lime_dict), LIME_METRIC, LIME_METHOD)

    # Case 4: Both SHAP and LIME results are available.
    else:
        final_features = {}
        shap_normalized = _normalise_weights(shap_dict)
        lime_normalized = _normalise_weights(lime_dict)
        for key in lime_normalized:
            if key in shap_normalized:
                final_features[key] = (shap_normalized[key] + lime_normalized[key])/2

        if not final_features: # Return None if SHAP and LIME have no common features.
            return None

        return _build_payload(model_name, final_features, COMBINED_METRIC, COMBINED_METHOD)

