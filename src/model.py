"""Pipelines, candidate models, tuning and saving.

Every model sits in one Pipeline (impute, scale, one-hot encode, estimator), so all
preprocessing is fitted on training rows only and travels inside the saved file.
"""
import joblib
import numpy as np
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.data_loader import ROOT
from src.feature_extraction import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, SEED,
                                    create_features)

MODEL_PATH = ROOT / "models" / "best_model.pkl"


def build_preprocessor(numeric=None, categorical=None, pca_components=None) -> ColumnTransformer:
    """Numbers: median fill, scale (and optional PCA). Text: most-common fill, one-hot."""
    numeric = NUMERIC_FEATURES if numeric is None else numeric
    categorical = CATEGORICAL_FEATURES if categorical is None else categorical
    num_steps = [("fill", SimpleImputer(strategy="median")),
                 ("scale", StandardScaler())]
    if pca_components:
        num_steps.append(
            ("pca", PCA(n_components=pca_components, random_state=SEED)))
    parts = []
    if numeric:
        parts.append(("num", Pipeline(num_steps), list(numeric)))
    if categorical:
        cat_steps = [("fill", SimpleImputer(strategy="most_frequent")),
                     ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                              min_frequency=5, sparse_output=False))]
        parts.append(("cat", Pipeline(cat_steps), list(categorical)))
    return ColumnTransformer(parts, remainder="drop")


def build_pipeline(estimator, numeric=None, categorical=None, pca_components=None, log_target=False):
    """Preprocessor + estimator. With log_target the model learns log(price) and predicts rupees."""
    pipe = Pipeline([("prep", build_preprocessor(numeric, categorical, pca_components)),
                     ("model", clone(estimator))])
    if log_target:
        return TransformedTargetRegressor(regressor=pipe, func=np.log, inverse_func=np.exp)
    return pipe


def candidate_models() -> dict:
    """Models that are compared. Edit this dictionary to add or remove a model."""
    return {
        "Baseline (median price)": DummyRegressor(strategy="median"),
        "Linear regression": LinearRegression(),
        "Ridge regression": Ridge(alpha=1.0),
        "Decision tree": DecisionTreeRegressor(random_state=SEED),
        "Random forest": RandomForestRegressor(n_estimators=200, random_state=SEED),
        "Gradient boosting": GradientBoostingRegressor(random_state=SEED),
    }


PARAM_GRIDS = {
    "Ridge regression": {"alpha": [0.01, 0.1, 1, 3, 10, 30, 100]},
    "Decision tree": {"max_depth": [4, 6, 8, 12, None], "min_samples_leaf": [1, 3, 5]},
    "Random forest": {"max_depth": [None, 10], "min_samples_leaf": [1, 3, 5],
                      "max_features": [1.0, 0.5]},
    "Gradient boosting": {"n_estimators": [100, 200, 400], "learning_rate": [0.05, 0.1],
                          "max_depth": [2, 3, 4]},
}


def tune(name, X, y, splits, log_target=False, numeric=None, categorical=None, pca_components=None):
    """Grid search with grouped folds. The best setting is refitted on all rows given."""
    prefix = "regressor__model__" if log_target else "model__"
    grid = {prefix + k: v for k, v in PARAM_GRIDS[name].items()}
    pipe = build_pipeline(
        candidate_models()[name], numeric, categorical, pca_components, log_target)
    search = GridSearchCV(pipe, grid, cv=splits, scoring="neg_root_mean_squared_error",
                          n_jobs=-1, refit=True)
    return search.fit(X, y)


def save_model(pipe, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    return path


def load_model(path=MODEL_PATH):
    return joblib.load(path)


def predict_price(pipe, specs):
    """Predict price from a cleaned specs table (before feature creation)."""
    return pipe.predict(create_features(specs)[NUMERIC_FEATURES + CATEGORICAL_FEATURES])
