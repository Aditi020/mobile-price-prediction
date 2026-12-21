"""Feature engineering: creation, transformation, extraction, selection and scaling.

Creation only uses values from the same row, so it is safe before the split.
Everything that learns from data (PCA, scaling, mutual information, encoding)
is fitted on training rows only.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

from src.data_loader import TARGET_COL
from src.preprocessing import brand_from_model

SEED = 42

BASE_NUMERIC = ["Memory", "RAM", "Battery_", "Rear Camera",
                "Front Camera", "AI Lens", "Mobile Height"]
CREATED_NUMERIC = ["Is 5G", "Storage per RAM"]
NUMERIC_FEATURES = BASE_NUMERIC + CREATED_NUMERIC
CATEGORICAL_FEATURES = ["Brand", "Chip Family"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
GROUP_COL = "Model Key"          # lower-case model name, used for grouping only

# Feature groups used in the ablation test
FEATURE_GROUPS = {
    "RAM": ["RAM"],
    "Storage": ["Memory"],
    "Rear camera": ["Rear Camera"],
    "Front camera": ["Front Camera"],
    "Battery": ["Battery_"],
    "Screen height": ["Mobile Height"],
    "AI lens": ["AI Lens"],
    "5G": ["Is 5G"],
    "Storage per RAM": ["Storage per RAM"],
    "Brand": ["Brand"],
    "Chip family": ["Chip Family"],
}

PRICE_BANDS = [0, 10000, 20000, 35000, np.inf]
PRICE_BAND_LABELS = ["Under ₹10,000", "₹10,000 to ₹20,000",
                     "₹20,000 to ₹35,000", "Over ₹35,000"]


# ---------- 1. creation ----------
def chip_family(processor: pd.Series) -> pd.Series:
    """Group the processor text into a chip family (Snapdragon, Dimensity, Helio ...)."""
    p = processor.astype(str).str.lower()
    conditions = [
        p.str.contains(r"\bios\b"),
        p.str.contains("tensor"),
        p.str.contains("exynos"),
        p.str.contains("dimensity"),
        p.str.contains("snapdragon"),
        p.str.contains(r"helio|mediatek|\bg\d{2}\b"),
        p.str.contains(r"unisoc|spreadtrum|sc98|\bt\d{3}\b"),
    ]
    labels = ["apple", "google tensor", "exynos",
              "dimensity", "snapdragon", "helio", "unisoc"]
    return pd.Series(np.select(conditions, labels, default="unknown"), index=processor.index)


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add Brand, Chip Family, Is 5G, Storage per RAM and the grouping key."""
    out = df.copy()
    out["Brand"] = brand_from_model(out["Model"])
    out["Chip Family"] = chip_family(out["Processor_"])
    out["Is 5G"] = out["Model"].str.lower().str.contains("5g").astype(int)
    out["Storage per RAM"] = out["Memory"] / out["RAM"]
    out[GROUP_COL] = out["Model"].str.lower()
    return out


def grouped_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = SEED):
    """Train/test split that keeps every row of one model on the same side."""
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(gss.split(df, groups=df[GROUP_COL]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


# ---------- 2. transformation ----------
def skew_table(X: pd.DataFrame, y: pd.Series, numeric: list) -> pd.DataFrame:
    """Skew before and after a log transform (price and number features)."""
    rows = {"Price (Prize)": (y.skew(), np.log(y).skew())}
    for c in numeric:
        rows[c] = (X[c].skew(), np.log1p(X[c]).skew())
    return pd.DataFrame(rows, index=["Skew", "Skew after log"]).T


def price_band_counts(y: pd.Series) -> pd.Series:
    """Number of phones in each price band (binning)."""
    bands = pd.cut(y, bins=PRICE_BANDS, labels=PRICE_BAND_LABELS)
    return bands.value_counts().reindex(PRICE_BAND_LABELS)


# ---------- 3. extraction ----------
def pca_summary(X_train: pd.DataFrame, cols: list, variance: float = 0.90):
    """PCA on scaled numeric features. Returns variance table, loadings, components for `variance`."""
    Z = StandardScaler().fit_transform(X_train[cols])
    pca = PCA(random_state=SEED).fit(Z)
    ratio = pca.explained_variance_ratio_
    table = pd.DataFrame({"Component": [f"PC{i + 1}" for i in range(len(ratio))],
                          "Explained (%)": ratio * 100,
                          "Cumulative (%)": np.cumsum(ratio) * 100})
    n = int(np.searchsorted(np.cumsum(ratio), variance) + 1)
    loadings = pd.DataFrame(pca.components_[:n].T, index=cols,
                            columns=[f"PC{i + 1}" for i in range(n)])
    return table, loadings, n


# ---------- 4. selection ----------
def selection_table(X_train: pd.DataFrame, y_train: pd.Series, numeric: list, categorical: list) -> pd.DataFrame:
    """Spearman correlation, mutual information and top-value share, on training rows."""
    feats = numeric + categorical
    X = X_train[feats].copy()
    for c in categorical:
        X[c] = X[c].astype("category").cat.codes
    discrete = [c in categorical or c in ("AI Lens", "Is 5G") for c in feats]
    mi = mutual_info_regression(
        X, y_train, discrete_features=discrete, random_state=SEED)
    out = pd.DataFrame({
        "Spearman with price": [X_train[c].corr(y_train, method="spearman") if c in numeric else np.nan
                                for c in feats],
        "Mutual information": mi,
        "Most common value (%)": [X_train[c].value_counts(normalize=True).iloc[0] * 100 for c in feats],
    }, index=feats)
    return out.sort_values("Mutual information", ascending=False)


# ---------- 5. scaling ----------
def scaling_check(X_train: pd.DataFrame, X_test: pd.DataFrame, cols: list) -> pd.DataFrame:
    """StandardScaler fitted on train only: means and spreads before and after."""
    scaler = StandardScaler().fit(X_train[cols])
    tr = pd.DataFrame(scaler.transform(X_train[cols]), columns=cols)
    te = pd.DataFrame(scaler.transform(X_test[cols]), columns=cols)
    return pd.DataFrame({
        "Train mean before": X_train[cols].mean(),
        "Train spread before": X_train[cols].std(),
        "Train mean after": tr.mean(),
        "Train spread after": tr.std(ddof=0),
        "Test mean after": te.mean(),
    })
