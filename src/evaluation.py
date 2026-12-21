"""Scores, cross-validation, importance, ablation and error analysis."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, cross_validate

from src.data_loader import ROOT
from src.feature_extraction import PRICE_BANDS, PRICE_BAND_LABELS, SEED
from src.model import build_pipeline

PRED_DIR = ROOT / "reports" / "predictions"
IMPORTANCE_PATH = ROOT / "reports" / "feature_importance.csv"
SCORING = {"mae": "neg_mean_absolute_error",
           "rmse": "neg_root_mean_squared_error", "r2": "r2"}


def score(y_true, y_pred) -> dict:
    """MAE, RMSE (both in rupees) and R²."""
    return {"MAE": mean_absolute_error(y_true, y_pred),
            "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
            "R²": r2_score(y_true, y_pred)}


# ---------- cross-validation ----------
def group_splits(X, y, groups, n_splits=5):
    """Folds that keep every row of one model together."""
    return list(GroupKFold(n_splits=n_splits).split(X, y, groups))


def random_splits(X, y, n_splits=5):
    """Ordinary shuffled folds (used only for the comparison)."""
    return list(KFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(X, y))


def cv_scores(pipe, X, y, splits) -> dict:
    """Score of every fold: MAE, RMSE and R²."""
    res = cross_validate(pipe, X, y, cv=splits, scoring=SCORING, n_jobs=1)
    return {"MAE": -res["test_mae"], "RMSE": -res["test_rmse"], "R²": res["test_r2"]}


def compare_models(models: dict, X, y, splits, **build_kwargs) -> pd.DataFrame:
    """Cross-validated MAE, RMSE and R² for each model (mean and spread over folds)."""
    rows = []
    for name, est in models.items():
        s = cv_scores(build_pipeline(est, **build_kwargs), X, y, splits)
        row = {"Model": name}
        for m, vals in s.items():
            row[m] = vals.mean()
            row[m + " spread"] = vals.std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows)


def show_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Readable table: mean ± spread."""
    out = pd.DataFrame({"Model": df["Model"]})
    for m in ["MAE", "RMSE"]:
        out[m + " (₹)"] = df[m].map("{:,.0f}".format) + \
            " ± " + df[m + " spread"].map("{:,.0f}".format)
    out["R²"] = df["R²"].map("{:.2f}".format) + \
        " ± " + df["R² spread"].map("{:.2f}".format)
    return out


# ---------- importance ----------
def permutation_table(pipe, X, y, n_repeats=30) -> pd.DataFrame:
    """Rise in RMSE (₹) when one original column is shuffled."""
    r = permutation_importance(pipe, X, y, scoring="neg_root_mean_squared_error",
                               n_repeats=n_repeats, random_state=SEED, n_jobs=1)
    out = pd.DataFrame({"Feature": X.columns, "Rise in RMSE (₹)": r.importances_mean,
                        "Spread": r.importances_std})
    return out.sort_values("Rise in RMSE (₹)", ascending=False).reset_index(drop=True)


def ablation_table(estimator, data, y, splits, numeric, categorical, removals: dict,
                   extra_categorical=None, **build_kwargs) -> pd.DataFrame:
    """Retrain without a feature group and compare grouped-CV RMSE with the full model.

    The change is measured fold by fold (same folds for both models), so the spread
    shown is the fold-to-fold variation of the change itself.
    """
    def run(num, cat):
        pipe = build_pipeline(estimator, num, cat, **build_kwargs)
        return cv_scores(pipe, data[num + cat], y, splits)

    full = run(numeric, categorical)
    rows = [{"Change": "All features", "RMSE": full["RMSE"].mean(), "Change in RMSE": 0.0,
             "Spread": np.nan, "Verdict": "-"}]

    def add_row(label, s, better, worse):
        diff = s["RMSE"] - full["RMSE"]
        delta, spread = diff.mean(), diff.std(ddof=1)
        verdict = worse if delta > spread else better if delta < - \
            spread else "No clear effect"
        rows.append({"Change": label, "RMSE": s["RMSE"].mean(), "Change in RMSE": delta,
                     "Spread": spread, "Verdict": verdict})

    for label, drop in removals.items():
        s = run([c for c in numeric if c not in drop], [
                c for c in categorical if c not in drop])
        add_row(f"Remove {label}", s, "Better without", "Needed")
    for extra in extra_categorical or []:
        add_row(f"Add {extra}", run(
            numeric, categorical + [extra]), "Helps", "Hurts")
    return pd.DataFrame(rows)


# ---------- error analysis ----------
def error_by_band(y_true, y_pred) -> pd.DataFrame:
    """MAE and average percentage error for each price band."""
    df = pd.DataFrame({"y": np.asarray(y_true), "pred": np.asarray(y_pred)})
    df["Price band"] = pd.cut(
        df["y"], bins=PRICE_BANDS, labels=PRICE_BAND_LABELS)
    df["error"] = (df["y"] - df["pred"]).abs()
    df["pct"] = df["error"] / df["y"] * 100
    g = df.groupby("Price band", observed=True)
    return pd.DataFrame({"Phones": g.size(), "MAE (₹)": g["error"].mean(),
                         "Average error (%)": g["pct"].mean()}).reset_index()


def biggest_misses(test_df, y_pred, n=5) -> pd.DataFrame:
    """The n test phones with the largest absolute error."""
    out = test_df[["Model", "RAM", "Memory", "Prize"]].copy()
    out["Predicted"] = np.asarray(y_pred)
    out["Error (₹)"] = out["Predicted"] - out["Prize"]
    return out.reindex(out["Error (₹)"].abs().sort_values(ascending=False).index).head(n)


# ---------- saving ----------
def save_table(df: pd.DataFrame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
