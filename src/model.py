"""Model training, tuning, prediction, and persistence.

Everything is wrapped in an sklearn Pipeline so that:
  - OneHotEncoder + StandardScaler are fitted on TRAIN only
  - best_model.pkl carries the preprocessing + model as one artifact
  - pipe.predict(new_raw_df) works end-to-end without manual scaling
"""
from pathlib import Path
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import GridSearchCV

from src.feature_extraction import NUMERIC_FEATURES, CATEGORICAL_FEATURES

MODEL_PATH = Path("models/best_model.pkl")


def build_preprocessor() -> ColumnTransformer:
    """Numeric -> StandardScaler ; Categorical -> OneHotEncoder."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(model) -> Pipeline:
    """Wrap a regressor with the shared preprocessor."""
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", model),
    ])


def candidate_models() -> dict:
    """Models to compare. Add/remove as needed."""
    return {
        "linear": LinearRegression(),
        "tree":   DecisionTreeRegressor(random_state=42),
        "rf":     RandomForestRegressor(random_state=42, n_jobs=-1),
        "gb":     GradientBoostingRegressor(random_state=42),
    }


def train_all(X_train, y_train) -> dict:
    """Fit every candidate pipeline and return {name: fitted_pipeline}."""
    fitted = {}
    for name, model in candidate_models().items():
        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
    return fitted


def tune_random_forest(X_train, y_train, cv: int = 5) -> GridSearchCV:
    """Hyperparameter search for RandomForest inside the pipeline."""
    pipe = build_pipeline(RandomForestRegressor(random_state=42, n_jobs=-1))
    param_grid = {
        "model__n_estimators": [100, 200],
        "model__max_depth":    [None, 10, 20],
        "model__min_samples_leaf": [1, 2],
    }
    grid = GridSearchCV(pipe, param_grid, cv=cv,
                        scoring="neg_root_mean_squared_error",
                        n_jobs=-1)
    grid.fit(X_train, y_train)
    return grid


def save_model(pipe: Pipeline, path: Path = MODEL_PATH) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    return path


def load_model(path: Path = MODEL_PATH) -> Pipeline:
    return joblib.load(path)


def predict(pipe: Pipeline, X) -> "np.ndarray":
    return pipe.predict(X)


def get_feature_names(pipe: Pipeline) -> list[str]:
    """Return final feature names after ColumnTransformer."""
    pre = pipe.named_steps["preprocessor"]
    return list(pre.get_feature_names_out())


def get_model_importances(pipe: Pipeline) -> "pd.Series":
    """Return feature importances or |coef| as a Series indexed by name."""
    import pandas as pd
    names = get_feature_names(pipe)
    model = pipe.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        vals = model.feature_importances_
    elif hasattr(model, "coef_"):
        vals = model.coef_
    else:
        return pd.Series(dtype=float)
    return pd.Series(vals, index=names).sort_values(key=abs, ascending=False)
