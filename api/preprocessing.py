"""Re-derive label encoders and feature defaults from the training CSV.

Mirrors the same kind of preprocessing pipeline used to train
random_forest_churn.joblib (drop dupes, drop NaN id, median/mode fill,
case-standardize categoricals, alphabetic label encoding) so that
inference inputs are encoded identically.
"""

from pathlib import Path
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "student_churn_dataset_dirty.csv"

ID_COL = "student_id"
TARGET = "churn"
CATEGORICAL_COLS = ["subscription_plan", "student_level"]


def build_artifacts():
    """Return (feature_order, encoders, defaults) for inference."""
    df = pd.read_csv(CSV_PATH)
    df = df.drop_duplicates()
    df = df.dropna(subset=[ID_COL])

    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    obj_cols = df.select_dtypes(include="object").columns
    df[obj_cols] = df[obj_cols].fillna("Unknown")

    df = df[df[TARGET].isin([0.0, 1.0])].copy()
    df[TARGET] = df[TARGET].astype(int)

    df = df.drop(columns=[ID_COL])

    for col in CATEGORICAL_COLS:
        df[col] = df[col].astype(str).str.upper().str.strip()

    encoders = {}
    for col in CATEGORICAL_COLS:
        classes = sorted(df[col].unique())
        encoders[col] = {value: idx for idx, value in enumerate(classes)}
        df[col] = df[col].map(encoders[col])

    feature_order = [c for c in df.columns if c != TARGET]

    defaults = {}
    for col in feature_order:
        if col in encoders:
            defaults[col] = int(df[col].mode().iloc[0])
        else:
            defaults[col] = float(df[col].median())

    return feature_order, encoders, defaults


def encode_input(raw: dict, feature_order: list, encoders: dict, defaults: dict) -> list:
    """Build a single feature row in the model's expected column order.

    Missing fields are filled from `defaults`. Categorical strings are looked
    up in `encoders`; unknown categories fall back to the column's default.
    """
    row = []
    for col in feature_order:
        if col in raw and raw[col] is not None and raw[col] != "":
            value = raw[col]
            if col in encoders:
                value = encoders[col].get(str(value).upper().strip(), defaults[col])
            else:
                value = float(value)
        else:
            value = defaults[col]
        row.append(value)
    return row
