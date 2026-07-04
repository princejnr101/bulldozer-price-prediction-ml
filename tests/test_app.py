from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import app as app_module
from app import (
    _extract_drive_file_id,
    _looks_like_html,
    app,
    ensure_model_file,
)


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


class TestLooksLikeHtml:
    def test_detects_doctype(self, tmp_path: Path) -> None:
        f = tmp_path / "a.bin"
        f.write_bytes(b"<!DOCTYPE html><html></html>")

        assert _looks_like_html(f) is True

    def test_detects_html_tag(self, tmp_path: Path) -> None:
        f = tmp_path / "b.bin"
        f.write_bytes(b"<html><body>hi</body></html>")

        assert _looks_like_html(f) is True

    def test_detects_leading_whitespace_before_tag(self, tmp_path: Path) -> None:
        f = tmp_path / "c.bin"
        f.write_bytes(b"   \n\t<div>oops</div>")

        assert _looks_like_html(f) is True

    def test_binary_content_is_not_html(self, tmp_path: Path) -> None:
        f = tmp_path / "d.bin"
        f.write_bytes(b"\x80\x03}q\x00.")  # pickle-ish binary header

        assert _looks_like_html(f) is False

    def test_missing_file_returns_false(self, tmp_path: Path) -> None:
        assert _looks_like_html(tmp_path / "does_not_exist.bin") is False


class TestExtractDriveFileId:
    def test_extracts_from_file_view_url(self) -> None:
        url = "https://drive.google.com/file/d/ABC123xyz/view?usp=sharing"

        assert _extract_drive_file_id(url) == "ABC123xyz"

    def test_extracts_from_uc_download_url(self) -> None:
        url = "https://drive.google.com/uc?export=download&id=FILE_ID_42"

        assert _extract_drive_file_id(url) == "FILE_ID_42"

    def test_extracts_id_query_param(self) -> None:
        url = "https://example.com/download?id=someid&foo=bar"

        assert _extract_drive_file_id(url) == "someid"

    def test_returns_none_when_no_id(self) -> None:
        assert _extract_drive_file_id("https://example.com/model.joblib") is None


class TestEnsureModelFile:
    def test_raises_when_url_missing_and_no_model(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.delenv("MODEL_URL", raising=False)
        monkeypatch.setattr(app_module, "MODEL_PATH", tmp_path / "model.joblib")

        with pytest.raises(RuntimeError, match="MODEL_URL"):
            ensure_model_file()

    def test_returns_early_when_model_exists(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        existing = tmp_path / "model.joblib"
        existing.write_bytes(b"binary-model")
        monkeypatch.setattr(app_module, "MODEL_PATH", existing)
        monkeypatch.delenv("MODEL_URL", raising=False)

        # Should not raise even though MODEL_URL is unset.
        assert ensure_model_file() is None


class TestEndpoints:
    def test_root_returns_metadata(self, client: TestClient) -> None:
        resp = client.get("/")

        assert resp.status_code == 200
        body = resp.json()
        assert body["predict"] == "/predict"
        assert body["health"] == "/health"

    def test_health_reports_status(self, client: TestClient) -> None:
        resp = client.get("/health")

        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert "model_loaded" in body
        assert "model_path_exists" in body

    def test_predict_returns_500_when_model_not_loaded(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # In the test environment no model is available, so model is None.
        monkeypatch.setattr(app_module, "model", None)
        monkeypatch.setattr(app_module, "load_error", "boom")
        client = TestClient(app)

        resp = client.post(
            "/predict",
            json={"saledate": "2012-11-19", "features": {"YearMade": 2005}},
        )

        assert resp.status_code == 500
        assert resp.json()["detail"] == "boom"

    def test_predict_uses_default_message_when_no_load_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(app_module, "model", None)
        monkeypatch.setattr(app_module, "load_error", None)
        client = TestClient(app)

        resp = client.post("/predict", json={"saledate": "2012-11-19", "features": {}})

        assert resp.status_code == 500
        assert resp.json()["detail"] == "Model not loaded"

    def test_predict_validation_error_on_missing_saledate(
        self, client: TestClient
    ) -> None:
        resp = client.post("/predict", json={"features": {}})

        assert resp.status_code == 422


class TestPredictWithStubModel:
    def test_predict_returns_prediction_and_clips_negatives(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class NegativeModel:
            def predict(self, df):
                return [-42.0]

        monkeypatch.setattr(app_module, "model", NegativeModel())
        client = TestClient(app)

        resp = client.post(
            "/predict",
            json={"saledate": "2012-11-19", "features": {"YearMade": 2005}},
        )

        assert resp.status_code == 200
        # Negative raw prediction is clipped to 0.0.
        assert resp.json()["prediction"] == 0.0

    def test_predict_returns_positive_prediction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class PositiveModel:
            def predict(self, df):
                return [25000.0]

        monkeypatch.setattr(app_module, "model", PositiveModel())
        client = TestClient(app)

        resp = client.post(
            "/predict",
            json={"saledate": "2012-11-19", "features": {"YearMade": 2005}},
        )

        assert resp.status_code == 200
        assert resp.json()["prediction"] == 25000.0

    def test_predict_recovers_from_missing_columns_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class PickyModel:
            def __init__(self) -> None:
                self.calls = 0

            def predict(self, df):
                self.calls += 1
                if self.calls == 1:
                    raise ValueError("columns are missing: {'Enclosure', 'state'}")
                return [1234.0]

        monkeypatch.setattr(app_module, "model", PickyModel())
        client = TestClient(app)

        resp = client.post(
            "/predict",
            json={"saledate": "2012-11-19", "features": {"YearMade": 2005}},
        )

        assert resp.status_code == 200
        assert resp.json()["prediction"] == 1234.0
