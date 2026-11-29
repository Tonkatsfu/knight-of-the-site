"""Tests for PaaS cloud deployment helpers (`config.py`, `bootstrap_cloud.py`, and Tier 1 env wiring)."""

from __future__ import annotations

import io
import zipfile

import httpx

from scripts.bootstrap_cloud import download_uci_arff
from tier1_edge.cli import _build_parser
from tier1_edge.inference_client import Tier1EdgeClient
from tier2_cloud.config import Settings


def test_settings_normalizes_paas_database_url(monkeypatch):
    monkeypatch.delenv("TIER2_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgres://user:pass@db.render.com:5432/knight")
    settings = Settings.from_env()
    assert settings.database_url == "postgresql+psycopg2://user:pass@db.render.com:5432/knight"

    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@db.render.com:5432/knight")
    assert (
        Settings.from_env().database_url
        == "postgresql+psycopg2://user:pass@db.render.com:5432/knight"
    )


def test_tier1_strips_trailing_slash_and_reads_env(monkeypatch, tmp_path):
    client = Tier1EdgeClient(
        "models/tier1_v1.onnx",
        tier2_url="https://knight-tier2.onrender.com/",
        queue_path=tmp_path / "q.json",
    )
    try:
        assert client.tier2_url == "https://knight-tier2.onrender.com"
    finally:
        client.close()

    monkeypatch.setenv("TIER2_URL", "https://knight-tier2.onrender.com")
    monkeypatch.setenv("TIER1_TIMEOUT_S", "15")
    args = _build_parser().parse_args(["https://www.google.com/"])
    assert args.tier2_url == "https://knight-tier2.onrender.com"
    assert args.timeout == 15.0


def test_download_uci_arff_extracts_from_zip(monkeypatch, tmp_path):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Training Dataset.arff", "@relation phishing\n@data\n")
    zip_bytes = buf.getvalue()

    def fake_get(url, *, follow_redirects=True, timeout=45.0):
        return httpx.Response(200, content=zip_bytes, request=httpx.Request("GET", url))

    monkeypatch.setattr("scripts.bootstrap_cloud.httpx.get", fake_get)
    dest = tmp_path / "phishing+websites" / "Training Dataset.arff"
    out = download_uci_arff(dest)
    assert out == dest
    assert dest.read_text(encoding="utf-8").startswith("@relation phishing")
