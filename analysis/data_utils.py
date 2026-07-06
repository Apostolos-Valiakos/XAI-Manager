# analysis/data_utils.py
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Replace inf/-inf with NaN then fill with column median (numeric) or mode (categorical)."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    for col in numeric_cols:
        if df[col].isna().any():
            fill = df[col].median()
            if np.isnan(fill):
                fill = 0.0
            df[col] = df[col].fillna(fill)
    return df


def _coerce_value(val):
    """Convert string-ified numbers to float; leave true categoricals as-is.

    Handles both dot ('1.5') and European comma ('1,5') decimal separators.
    """
    if isinstance(val, str):
        try:
            return float(val)
        except ValueError:
            try:
                return float(val.replace(",", "."))
            except ValueError:
                return val
    return val


def load_and_encode_data(input_features: dict, bg_path: str = None):
    """
    Loads and encodes features for XAI algorithms.

    String values that parse as numbers (e.g. "1", "0.5") are coerced to float
    so they are treated as numeric, not categorical.  Only strings that cannot be
    parsed as numbers (e.g. "AMF", "TCP") are treated as categorical.

    When no background CSV is supplied for numeric-only features, generates 100
    synthetic rows with small Gaussian noise so SHAP/LIME have variance to work
    with.  Sets bg_is_synthetic=True in that case so algorithms that need real
    background data (DiCE) can skip themselves.
    """
    coerced = {k: _coerce_value(v) for k, v in input_features.items()}
    input_df = _clean_dataframe(pd.DataFrame([coerced]))
    feature_names = list(coerced.keys())
    cat_features = [col for col in feature_names if isinstance(coerced[col], str)]

    if cat_features and not bg_path:
        raise ValueError("Background CSV is required when using categorical features.")

    bg_is_synthetic = False

    if bg_path:
        bg_df = pd.read_csv(bg_path)
        available_cols = [col for col in feature_names if col in bg_df.columns]
        missing = set(feature_names) - set(available_cols)
        if missing:
            raise ValueError(f"Background CSV is missing columns: {missing}")
        bg_df = bg_df[available_cols]
        if len(bg_df) > 500:
            bg_df = bg_df.sample(n=500, random_state=42)
        bg_df = _clean_dataframe(bg_df)
    else:
        bg_df = pd.concat([input_df] * 100, ignore_index=True)
        for col in feature_names:
            if col not in cat_features:
                val = bg_df[col].iloc[0]
                std_dev = abs(val) * 0.05 if val != 0 else 0.1
                bg_df[col] = bg_df[col] + np.random.normal(0, std_dev, 100)
        bg_is_synthetic = True

    encoded_bg_df = bg_df.copy()
    encoded_input_df = input_df.copy()
    label_encoders = {}

    if cat_features:
        for col in cat_features:
            le = LabelEncoder()
            le.fit(bg_df[col].astype(str).tolist() + [str(input_df[col].iloc[0])])
            label_encoders[col] = le
            encoded_bg_df[col] = le.transform(bg_df[col].astype(str))
            encoded_input_df[col] = le.transform(input_df[col].astype(str))

    return {
        "feature_names": feature_names,
        "cat_features": cat_features,
        "label_encoders": label_encoders,
        "encoded_input_df": encoded_input_df,
        "encoded_bg_df": encoded_bg_df,
        "original_bg_df": bg_df,
        "bg_is_synthetic": bg_is_synthetic,
    }
