from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_squared_log_error,
    make_scorer,
    r2_score,
)


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Logarithmic Error with negative-prediction clipping."""
    y_pred = np.maximum(0, y_pred)
    return float(np.sqrt(mean_squared_log_error(y_true, y_pred)))


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute standard regression metrics (RMSE, RMSLE, MAE, R²)."""
    y_pred_clip = np.maximum(0, y_pred)
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "rmsle": float(np.sqrt(mean_squared_log_error(y_true, y_pred_clip))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def make_rmsle_scorer():
    """Sklearn-compatible scorer (negative RMSLE, higher is better)."""
    return make_scorer(lambda yt, yp: -rmsle(yt, yp), greater_is_better=True)
