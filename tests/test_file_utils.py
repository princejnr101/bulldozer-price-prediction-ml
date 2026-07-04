from __future__ import annotations

from pathlib import Path

import pytest

from src.file_utils import find_first_existing, find_kaggle_csv


class TestFindFirstExisting:
    def test_returns_first_existing_path(self, tmp_path: Path) -> None:
        missing = tmp_path / "missing.csv"
        existing = tmp_path / "existing.csv"
        existing.write_text("data")

        result = find_first_existing([missing, existing])

        assert result == existing

    def test_returns_earliest_when_multiple_exist(self, tmp_path: Path) -> None:
        first = tmp_path / "a.csv"
        second = tmp_path / "b.csv"
        first.write_text("1")
        second.write_text("2")

        result = find_first_existing([first, second])

        assert result == first

    def test_raises_when_none_exist(self, tmp_path: Path) -> None:
        paths = [tmp_path / "nope1.csv", tmp_path / "nope2.csv"]

        with pytest.raises(FileNotFoundError) as exc_info:
            find_first_existing(paths)

        message = str(exc_info.value)
        assert "None of these paths exist" in message
        assert "nope1.csv" in message
        assert "nope2.csv" in message

    def test_raises_on_empty_iterable(self) -> None:
        with pytest.raises(FileNotFoundError):
            find_first_existing([])

    def test_accepts_a_generator(self, tmp_path: Path) -> None:
        existing = tmp_path / "gen.csv"
        existing.write_text("x")

        result = find_first_existing(p for p in [tmp_path / "no.csv", existing])

        assert result == existing


class TestFindKaggleCsv:
    def test_finds_plain_csv_in_cwd(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "TrainAndValid.csv"
        target.write_text("col")

        result = find_kaggle_csv("TrainAndValid")

        assert result.resolve() == target.resolve()

    def test_finds_csv_in_data_folder(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        target = data_dir / "Test.csv"
        target.write_text("col")

        result = find_kaggle_csv("Test")

        assert result.resolve() == target.resolve()

    def test_prefers_cwd_over_data_folder(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        cwd_file = tmp_path / "TrainAndValid.csv"
        cwd_file.write_text("cwd")
        data_dir = tmp_path / "data"
        data_dir.mkdir()
        (data_dir / "TrainAndValid.csv").write_text("data")

        result = find_kaggle_csv("TrainAndValid")

        assert result.resolve() == cwd_file.resolve()

    def test_finds_parenthesized_variant(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "TrainAndValid (1).csv"
        target.write_text("col")

        result = find_kaggle_csv("TrainAndValid")

        assert result.resolve() == target.resolve()

    def test_finds_double_extension_variant(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "TrainAndValid.csv.csv"
        target.write_text("col")

        result = find_kaggle_csv("TrainAndValid")

        assert result.resolve() == target.resolve()

    def test_finds_glob_matched_variant(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)
        target = tmp_path / "TrainAndValid_final.csv"
        target.write_text("col")

        result = find_kaggle_csv("TrainAndValid")

        assert result.resolve() == target.resolve()

    def test_raises_when_no_match(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.chdir(tmp_path)

        with pytest.raises(FileNotFoundError):
            find_kaggle_csv("TrainAndValid")
