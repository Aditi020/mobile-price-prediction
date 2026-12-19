"""Regenerate report figures from saved artifacts.

Expects these files to exist (produced by notebooks 02, 04, and 05):
  data/processed/cleaned_data.csv
  models/best_model.pkl
  reports/predictions/test_predictions.csv
  reports/feature_importance.csv
"""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
FIG_DIR = Path("reports/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)

CLEANED = Path("data/processed/cleaned_data.csv")
PREDS   = Path("reports/predictions/test_predictions.csv")
IMP     = Path("reports/feature_importance.csv")
TARGET  = "Prize"


def fig_price_distribution():
    df = pd.read_csv(CLEANED)
    plt.figure(figsize=(8, 4))
    sns.histplot(df[TARGET], bins=40, kde=True)
    plt.title("Price distribution")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "price_distribution.png", dpi=150)
    plt.close()


def fig_correlation_heatmap():
    df = pd.read_csv(CLEANED)
    num = df.select_dtypes("number")
    plt.figure(figsize=(9, 7))
    sns.heatmap(num.corr(), annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation heatmap")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()


def fig_feature_importance():
    imp = pd.read_csv(IMP, index_col=0).sort_values("importance", ascending=True)
    plt.figure(figsize=(8, 6))
    imp["importance"].plot(kind="barh")
    plt.title("Feature importance (best model)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=150)
    plt.close()


def fig_actual_vs_predicted():
    df = pd.read_csv(PREDS)
    plt.figure(figsize=(6, 6))
    plt.scatter(df["y_true"], df["y_pred"], alpha=0.6)
    lo = min(df["y_true"].min(), df["y_pred"].min())
    hi = max(df["y_true"].max(), df["y_pred"].max())
    plt.plot([lo, hi], [lo, hi], "r--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    plt.title("Actual vs Predicted (test set)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "actual_vs_predicted.png", dpi=150)
    plt.close()


def fig_residuals():
    df = pd.read_csv(PREDS)
    plt.figure(figsize=(8, 4))
    sns.histplot(df["residual"], bins=40, kde=True)
    plt.title("Residuals")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "residuals.png", dpi=150)
    plt.close()


def main():
    fig_price_distribution()
    fig_correlation_heatmap()
    fig_feature_importance()
    fig_actual_vs_predicted()
    fig_residuals()
    print("Figures written to", FIG_DIR)


if __name__ == "__main__":
    main()