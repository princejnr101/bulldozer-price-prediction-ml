from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

from src.evaluation import evaluate, make_rmsle_scorer
from src.file_utils import find_kaggle_csv
from src.pipeline import build_model_pipeline
from src.preprocess import add_dateparts, cast_object_to_category, drop_datetime_columns, split_feature_columns
from src.reporting import feature_importance_report

MODELS_DIR = Path("models"); MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR = Path("reports"); REPORTS_DIR.mkdir(exist_ok=True)


def main():
    train_path = find_kaggle_csv("TrainAndValid")
    df = pd.read_csv(train_path, low_memory=False, parse_dates=["saledate"])
    df = df.sort_values("saledate").reset_index(drop=True)

    split_date = pd.to_datetime("2012-01-01")
    train_df = df[df["saledate"] < split_date].copy()
    valid_df = df[df["saledate"] >= split_date].copy()

    train_df = add_dateparts(train_df, "saledate", drop=True)
    valid_df = add_dateparts(valid_df, "saledate", drop=True)

    target = "SalePrice"
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target].values
    X_valid = valid_df.drop(columns=[target])
    y_valid = valid_df[target].values

    X_train = cast_object_to_category(X_train)
    X_valid = cast_object_to_category(X_valid)

    X_train = drop_datetime_columns(X_train)
    X_valid = drop_datetime_columns(X_valid)

    X_valid = X_valid.reindex(columns=X_train.columns)

    num_cols, cat_cols = split_feature_columns(X_train)

    pipe = build_model_pipeline(num_cols, cat_cols)

    pipe.fit(X_train, y_train)
    base_pred = pipe.predict(X_valid)
    baseline = evaluate(y_valid, base_pred)

    scorer = make_rmsle_scorer()

    param_dist = {
        "model__n_estimators": [200, 400, 700],
        "model__max_depth": [None, 10, 20, 30],
        "model__max_features": ["sqrt", "log2", 0.5],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
    }

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_dist,
        n_iter=20,
        scoring=scorer,
        cv=3,
        random_state=42,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    best = search.best_estimator_

    tuned_pred = best.predict(X_valid)
    tuned = evaluate(y_valid, tuned_pred)

    joblib.dump(best, MODELS_DIR / "model.joblib")

    out = {
        "baseline": baseline,
        "tuned": tuned,
        "best_params": search.best_params_,
        "train_path_used": str(train_path),
        "split_date": "2012-01-01",
    }
    (MODELS_DIR / "metrics.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    rf = best.named_steps["model"]
    feature_names = num_cols + cat_cols
    feature_importance_report(rf.feature_importances_, feature_names, REPORTS_DIR)

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
