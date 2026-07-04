from __future__ import annotations

from typing import List

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


def build_preprocessor(num_cols: List[str], cat_cols: List[str]) -> ColumnTransformer:
    """Construct the shared ColumnTransformer for numeric/categorical columns."""
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric, num_cols),
            ("cat", categorical, cat_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def build_model_pipeline(
    num_cols: List[str],
    cat_cols: List[str],
    n_estimators: int = 200,
    random_state: int = 42,
    max_features: str = "sqrt",
) -> Pipeline:
    """Build the full preprocessing + RandomForest pipeline."""
    pre = build_preprocessor(num_cols, cat_cols)
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
        max_features=max_features,
    )
    return Pipeline([("preprocess", pre), ("model", model)])
