from __future__ import annotations

import math

import numpy as np
import pytest

from train import evaluate, rmsle


class TestRmsle:
    def test_zero_for_perfect_predictions(self) -> None:
        y = np.array([100.0, 200.0, 300.0])

        assert rmsle(y, y) == pytest.approx(0.0)

    def test_matches_manual_formula(self) -> None:
        y_true = np.array([100.0, 200.0])
        y_pred = np.array([120.0, 180.0])

        expected = math.sqrt(
            np.mean(
                [
                    (math.log1p(120) - math.log1p(100)) ** 2,
                    (math.log1p(180) - math.log1p(200)) ** 2,
                ]
            )
        )

        assert rmsle(y_true, y_pred) == pytest.approx(expected)

    def test_clips_negative_predictions_to_zero(self) -> None:
        y_true = np.array([10.0, 20.0])
        neg_pred = np.array([-5.0, 20.0])
        clipped_pred = np.array([0.0, 20.0])

        assert rmsle(y_true, neg_pred) == pytest.approx(rmsle(y_true, clipped_pred))

    def test_returns_float(self) -> None:
        result = rmsle(np.array([1.0, 2.0]), np.array([1.0, 3.0]))

        assert isinstance(result, float)


class TestEvaluate:
    def test_returns_expected_keys(self) -> None:
        y = np.array([1.0, 2.0, 3.0])

        metrics = evaluate(y, y)

        assert set(metrics.keys()) == {"rmse", "rmsle", "mae", "r2"}

    def test_perfect_prediction_metrics(self) -> None:
        y = np.array([10.0, 20.0, 30.0])

        metrics = evaluate(y, y)

        assert metrics["rmse"] == pytest.approx(0.0)
        assert metrics["rmsle"] == pytest.approx(0.0)
        assert metrics["mae"] == pytest.approx(0.0)
        assert metrics["r2"] == pytest.approx(1.0)

    def test_all_values_are_floats(self) -> None:
        metrics = evaluate(np.array([1.0, 2.0, 3.0]), np.array([1.5, 2.5, 2.0]))

        for value in metrics.values():
            assert isinstance(value, float)

    def test_known_error_values(self) -> None:
        y_true = np.array([0.0, 10.0, 20.0])
        y_pred = np.array([2.0, 8.0, 24.0])

        metrics = evaluate(y_true, y_pred)

        # MAE = mean(|2|, |2|, |4|) = 8/3
        assert metrics["mae"] == pytest.approx(8.0 / 3.0)
        # RMSE = sqrt(mean(4, 4, 16)) = sqrt(8)
        assert metrics["rmse"] == pytest.approx(math.sqrt(8.0))

    def test_rmsle_clips_negative_predictions(self) -> None:
        y_true = np.array([5.0, 10.0])
        y_pred = np.array([-3.0, 10.0])

        metrics = evaluate(y_true, y_pred)

        # rmsle uses clipped predictions and should be finite / non-negative.
        assert metrics["rmsle"] >= 0.0
        assert math.isfinite(metrics["rmsle"])
