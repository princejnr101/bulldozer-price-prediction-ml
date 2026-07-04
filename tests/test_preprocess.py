from __future__ import annotations

import numpy as np
import pandas as pd

from src.preprocess import add_dateparts

DATEPART_SUFFIXES = [
    "year",
    "month",
    "day",
    "dayofweek",
    "dayofyear",
    "quarter",
    "is_month_start",
    "is_month_end",
    "is_quarter_start",
    "is_quarter_end",
]


class TestAddDateparts:
    def test_adds_all_datepart_columns(self) -> None:
        df = pd.DataFrame({"saledate": ["2012-11-19"]})

        out = add_dateparts(df, "saledate", drop=True)

        for suffix in DATEPART_SUFFIXES:
            assert f"saledate_{suffix}" in out.columns

    def test_extracts_correct_values(self) -> None:
        # 2012-11-19 is a Monday, day 324 of the year, Q4.
        df = pd.DataFrame({"saledate": ["2012-11-19"]})

        out = add_dateparts(df, "saledate", drop=True)
        row = out.iloc[0]

        assert row["saledate_year"] == 2012
        assert row["saledate_month"] == 11
        assert row["saledate_day"] == 19
        assert row["saledate_dayofweek"] == 0  # Monday
        assert row["saledate_dayofyear"] == 324
        assert row["saledate_quarter"] == 4

    def test_drops_original_column_when_drop_true(self) -> None:
        df = pd.DataFrame({"saledate": ["2012-11-19"]})

        out = add_dateparts(df, "saledate", drop=True)

        assert "saledate" not in out.columns

    def test_keeps_original_column_when_drop_false(self) -> None:
        df = pd.DataFrame({"saledate": ["2012-11-19"]})

        out = add_dateparts(df, "saledate", drop=False)

        assert "saledate" in out.columns
        assert pd.api.types.is_datetime64_any_dtype(out["saledate"])

    def test_returns_unchanged_copy_when_column_missing(self) -> None:
        df = pd.DataFrame({"other": [1, 2, 3]})

        out = add_dateparts(df, "saledate", drop=True)

        assert list(out.columns) == ["other"]
        # It is a copy, not the same object.
        assert out is not df

    def test_does_not_mutate_input(self) -> None:
        df = pd.DataFrame({"saledate": ["2012-11-19"], "keep": [1]})
        original_columns = list(df.columns)

        add_dateparts(df, "saledate", drop=True)

        assert list(df.columns) == original_columns
        assert "saledate" in df.columns

    def test_boolean_flags_are_int8(self) -> None:
        df = pd.DataFrame({"saledate": ["2012-01-01"]})

        out = add_dateparts(df, "saledate", drop=True)

        for suffix in [
            "is_month_start",
            "is_month_end",
            "is_quarter_start",
            "is_quarter_end",
        ]:
            assert out[f"saledate_{suffix}"].dtype == np.int8

    def test_month_and_quarter_start_flag_set(self) -> None:
        df = pd.DataFrame({"saledate": ["2012-01-01"]})

        out = add_dateparts(df, "saledate", drop=True)
        row = out.iloc[0]

        assert row["saledate_is_month_start"] == 1
        assert row["saledate_is_quarter_start"] == 1
        assert row["saledate_is_month_end"] == 0

    def test_invalid_date_becomes_nat_derived_values(self) -> None:
        df = pd.DataFrame({"saledate": ["not-a-date"]})

        out = add_dateparts(df, "saledate", drop=True)

        # Coerced to NaT -> numeric dateparts become NaN.
        assert pd.isna(out.iloc[0]["saledate_year"])

    def test_custom_date_column_name(self) -> None:
        df = pd.DataFrame({"created": ["2020-06-15"]})

        out = add_dateparts(df, "created", drop=True)

        assert "created_year" in out.columns
        assert out.iloc[0]["created_year"] == 2020

    def test_multiple_rows(self) -> None:
        df = pd.DataFrame({"saledate": ["2012-11-19", "2013-03-05"]})

        out = add_dateparts(df, "saledate", drop=True)

        assert list(out["saledate_year"]) == [2012, 2013]
        assert list(out["saledate_month"]) == [11, 3]
