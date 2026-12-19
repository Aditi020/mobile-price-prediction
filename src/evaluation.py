"""Evaluation metrics + artifact writing (predictions, metrics, importances)."""
from pathlib import Path
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.model import get_model_importances

PRED_DIR = Path("reports/predictions")
IMP_PATH = Path("reports/feature_importance.csv")


def evaluate(pipe, X_test, y_test) -> dict:
    """Return MAE, RMSE, R^2 for a fitted pipeline."""
    preds = pipe.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    return {
        "mae":  mean_absolute_error(y_test, preds),
        "rmse": mse ** 0.5,
        "r2":   r2_score(y_test, preds),
    }


def evaluate_candidates(fitted: dict, X_test, y_test) -> pd.DataFrame:
    """Evaluate every fitted candidate; return a sorted DataFrame."""
    rows = []
    for name, pipe in fitted.items():
        m = evaluate(pipe, X_test, y_test)
        m["model"] = name
        rows.append(m)
    df = pd.DataFrame(rows)[["model", "mae", "rmse", "r2"]]
    return df.sort_values("rmse").reset_index(drop=True)


def save_metrics(df: pd.DataFrame, path: Path = PRED_DIR / "metrics.csv") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def save_predictions(pipe, X_test, y_test,
                     path: Path = PRED_DIR / "test_predictions.csv") -> Path:
    preds = pipe.predict(X_test)
    df = pd.DataFrame({
        "y_true": y_test.values if hasattr(y_test, "values") else y_test,
        "y_pred": preds,
        "residual": (y_test - preds) if hasattr(y_test, "values") else None,
    })
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def save_importances(pipe, path: Path = IMP_PATH) -> Path:
    imp = get_model_importances(pipe)
    path.parent.mkdir(parents=True, exist_ok=True)
    imp.to_csv(path, header=["importance"])
    return path
