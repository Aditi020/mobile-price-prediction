"""Feature-extraction helpers.

Two responsibilities:
  1. Pre-split exploratory analysis (correlation with target, mutual info)
  2. Column lists that the Pipeline will consume:
       - NUMERIC_FEATURES   -> StandardScaler
       - CATEGORICAL_FEATURES -> OneHotEncoder
     (scaling/encoding itself happens INSIDE the Pipeline, on train only)
"""
import pandas as pd
import numpy as np
from sklearn.feature_selection import mutual_info_regression

from src.data_loader import TARGET_COL

NUMERIC_FEATURES = [
    "Memory", "RAM", "Battery_",
    "Rear Camera", "Front Camera",
    "AI Lens", "Mobile Height",
]

CATEGORICAL_FEATURES = [
    "Model", "Colour", "Processor_",
]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def correlation_with_target(df: pd.DataFrame) -> pd.Series:
    """Pearson correlation of numeric features vs Prize, sorted."""
    corr = df[NUMERIC_FEATURES + [TARGET_COL]].corr(numeric_only=True)[TARGET_COL]
    return corr.drop(TARGET_COL).sort_values(key=abs, ascending=False)


def mutual_information(df: pd.DataFrame, random_state: int = 42) -> pd.Series:
    """Mutual information between numeric features and Prize."""
    X = df[NUMERIC_FEATURES].fillna(df[NUMERIC_FEATURES].median())
    y = df[TARGET_COL]
    mi = mutual_info_regression(X, y, random_state=random_state)
    return pd.Series(mi, index=NUMERIC_FEATURES).sort_values(ascending=False)


def describe_feature_set() -> dict:
    """Return the feature groups the Pipeline expects."""
    return {
        "numeric":     NUMERIC_FEATURES,
        "categorical": CATEGORICAL_FEATURES,
        "target":      TARGET_COL,
    }
