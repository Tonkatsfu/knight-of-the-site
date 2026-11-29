"""Tests for Phase 4 continual retraining, quality gating, FastAPI endpoints, and OTA promotion."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pytest
from sklearn.dummy import DummyClassifier

from scripts.run_continual_retrain import main as retrain_cli_main
from shared.data_loader import DatasetSplit, PhishingDatasetSplits
from shared.feature_schema import ALLOWED_FEATURE_VALUES, ALL_FEATURES, TIER1_FEATURES, TIER2_HEAVY_FEATURES
from shared.lexical_extractor import extract_lexical_features
from shared.model_training import export_tier1_onnx, train_tier1_model, train_tier2_model
from tier1_edge.inference_client import Tier1EdgeClient
from tier2_cloud.app import create_app
from tier2_cloud.config import Settings
from tier2_cloud.db import ModelVersion, RetrainRun, ScanEvent, init_db, make_engine
from tier2_cloud.heavy_extractor import HeavyFeatureExtractor, HttpFetchResult, TlsProbeResult
from tier2_cloud.model_registry import bootstrap_models, get_active_model
from tier2_cloud.retrainer import (
    ContinualRetrainer,
    count_labeled_events,
    load_labeled_scan_events,
    next_model_version,
)
from tier2_cloud.scoring import Tier2Scorer


def _make_synthetic_splits(seed: int = 42) -> PhishingDatasetSplits:
    """Build a small deterministic 30-feature dataset whose domain matches ALLOWED_FEATURE_VALUES."""
    rng = np.random.default_rng(seed)

    def build_split(n: int) -> DatasetSplit:
        y = np.array([i % 2 for i in range(n)], dtype=np.int64)
        X = np.empty((n, 30), dtype=np.float32)
        for col_idx, name in enumerate(ALL_FEATURES):
            choices = sorted(ALLOWED_FEATURE_VALUES[name])
            if col_idx in (0, 1, 7, 13, 25):
                # Give a clear signal correlated with label y so classifiers achieve high F1
                X[:, col_idx] = np.where(y == 1, choices[0], choices[-1])
                flip = rng.random(n) < 0.08
                X[flip, col_idx] = rng.choice(choices, size=int(np.sum(flip)))
            else:
                X[:, col_idx] = rng.choice(choices, size=n)
        return DatasetSplit(X_all=X, y=y)

    return PhishingDatasetSplits(
        train=build_split(120),
        stream=build_split(40),
        test=build_split(60),
    )


def _sample_event_dicts(label: int) -> tuple[dict[str, int], dict[str, int]]:
    t1 = {name: (min(ALLOWED_FEATURE_VALUES[name]) if label == 1 else max(ALLOWED_FEATURE_VALUES[name])) for name in TIER1_FEATURES}
    t2 = {name: (min(ALLOWED_FEATURE_VALUES[name]) if label == 1 else max(ALLOWED_FEATURE_VALUES[name])) for name in TIER2_HEAVY_FEATURES}
    return t1, t2


@pytest.fixture
def retrain_env(tmp_path):
    splits = _make_synthetic_splits()
    models_dir = tmp_path / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    t1_v1 = train_tier1_model(splits.train)
    export_tier1_onnx(t1_v1, models_dir / "tier1_v1.onnx", version="v1")
    t2_v1 = train_tier2_model(splits.train)
    joblib.dump(t2_v1, models_dir / "tier2_v1.joblib", compress=3)

    db_url = f"sqlite:///{(tmp_path / 'retrain_test.db').as_posix()}"
    engine = make_engine(db_url)
    session_factory = init_db(engine)
    bootstrap_models(session_factory, models_dir)
    scorer = Tier2Scorer.from_joblib(models_dir / "tier2_v1.joblib", version="v1")

    yield {
        "tmp_path": tmp_path,
        "db_url": db_url,
        "engine": engine,
        "session_factory": session_factory,
        "models_dir": models_dir,
        "scorer": scorer,
        "splits": splits,
    }
    engine.dispose()


def _insert_scan_event(
    session_factory,
    *,
    url: str = "http://example.com/login",
    label: int | None = None,
    label_source: str | None = None,
) -> int:
    t1, heavy = _sample_event_dicts(label if label in (0, 1) else 0)
    status = {name: "ok" for name in TIER2_HEAVY_FEATURES}
    ev = ScanEvent(
        url=url,
        user_reported=(label == 1),
        tier1_features=t1,
        tier1_probability=0.5,
        tier1_model_version="v1",
        heavy_features=heavy,
        heavy_feature_status=status,
        extraction_ms=10.0,
        tier2_probability=0.5,
        verdict="phishing" if label == 1 else "legitimate",
        tier2_model_version="v1",
        label=label,
        label_source=label_source,
    )
    with session_factory() as session:
        session.add(ev)
        session.commit()
        session.refresh(ev)
        return ev.id


def test_load_labeled_scan_events_filters_unlabeled_and_invalid(retrain_env):
    sf = retrain_env["session_factory"]
    _insert_scan_event(sf, url="http://unlabeled.example/", label=None)
    id_legit = _insert_scan_event(sf, url="https://legit.example/", label=0, label_source="analyst")
    id_phish = _insert_scan_event(sf, url="http://phish.example/", label=1, label_source="user_report")
    _insert_scan_event(sf, url="http://badlabel.example/", label=99, label_source="corrupt")

    X_db, y_db, max_id = load_labeled_scan_events(sf)
    assert X_db.shape == (2, 30)
    assert y_db.tolist() == [0, 1]
    assert max_id == id_phish
    assert id_legit < id_phish


def test_retrain_skips_when_below_threshold_and_promotes_when_threshold_met(retrain_env):
    sf = retrain_env["session_factory"]
    models_dir = retrain_env["models_dir"]
    scorer = retrain_env["scorer"]
    splits = retrain_env["splits"]

    retrainer = ContinualRetrainer(
        sf,
        models_dir,
        scorer=scorer,
        splits_loader=lambda: splits,
        min_new_labels=3,
    )

    # Only 2 labeled events -> below threshold -> skipped
    _insert_scan_event(sf, label=1, label_source="user_report")
    _insert_scan_event(sf, label=0, label_source="analyst")

    skip_res = retrainer.retrain(trigger="threshold", force=False)
    assert skip_res.status == "skipped"
    assert skip_res.promoted is False
    assert scorer.model_version == "v1"
    assert next_model_version(sf, models_dir) == "v2"

    # Add 3rd labeled event -> reaches min_new_labels=3 -> promotes v2
    _insert_scan_event(sf, label=1, label_source="user_report")
    assert retrainer.should_auto_retrain() is True

    promo_res = retrainer.retrain(trigger="threshold", force=False)
    assert promo_res.status == "promoted"
    assert promo_res.promoted is True
    assert promo_res.previous_version == "v1"
    assert promo_res.candidate_version == "v2"
    assert promo_res.db_labeled_samples == 3
    assert promo_res.tier1_onnx_bytes is not None and promo_res.tier1_onnx_bytes <= 100 * 1024

    assert (models_dir / "tier1_v2.onnx").is_file()
    assert (models_dir / "tier2_v2.joblib").is_file()
    assert get_active_model(sf, "tier1").version == "v2"
    assert get_active_model(sf, "tier2").version == "v2"
    assert scorer.model_version == "v2"

    # Immediately running unforced retrain again skips since 0 new labels since v2
    _, new_after, _ = count_labeled_events(sf)
    assert new_after == 0
    second_skip = retrainer.retrain(trigger="threshold", force=False)
    assert second_skip.status == "skipped"


def test_retrain_quality_gate_rejects_degraded_candidate(retrain_env):
    sf = retrain_env["session_factory"]
    models_dir = retrain_env["models_dir"]
    scorer = retrain_env["scorer"]
    splits = retrain_env["splits"]

    def broken_tier1_trainer(split: DatasetSplit):
        clf = DummyClassifier(strategy="constant", constant=0)
        clf.fit(split.X_tier1, split.y)
        return clf

    retrainer = ContinualRetrainer(
        sf,
        models_dir,
        scorer=scorer,
        splits_loader=lambda: splits,
        min_new_labels=1,
        max_f1_drop=0.02,
        tier1_trainer=broken_tier1_trainer,
    )
    _insert_scan_event(sf, label=1, label_source="user_report")

    res = retrainer.retrain(trigger="manual", force=True)
    assert res.status == "rejected"
    assert res.promoted is False
    assert "Quality gate rejected" in res.reason
    assert not (models_dir / "tier1_v2.onnx").exists()
    assert not (models_dir / "tier2_v2.joblib").exists()
    assert get_active_model(sf, "tier1").version == "v1"
    assert scorer.model_version == "v1"


def test_retrain_rejects_oversized_onnx_model(retrain_env, monkeypatch):
    import tier2_cloud.retrainer as retrainer_mod

    monkeypatch.setattr(retrainer_mod, "MAX_TIER1_ONNX_BYTES", 64)
    sf = retrain_env["session_factory"]
    models_dir = retrain_env["models_dir"]
    scorer = retrain_env["scorer"]
    splits = retrain_env["splits"]

    retrainer = ContinualRetrainer(
        sf,
        models_dir,
        scorer=scorer,
        splits_loader=lambda: splits,
        min_new_labels=1,
    )
    _insert_scan_event(sf, label=1, label_source="user_report")
    res = retrainer.retrain(trigger="manual", force=True)
    assert res.status == "rejected"
    assert res.promoted is False
    assert "exceeds 64 B budget" in res.reason
    assert not (models_dir / "tier1_v2.onnx").exists()
    assert not (models_dir / "tier2_v2.joblib").exists()
    assert get_active_model(sf, "tier1").version == "v1"


def test_phase4_api_endpoints_and_ota_sync_e2e(retrain_env, tmp_path):
    models_dir = retrain_env["models_dir"]
    splits = retrain_env["splits"]
    now = datetime.now(timezone.utc)
    fake_extractor = HeavyFeatureExtractor(
        budget_s=1.0,
        blocklist_path=None,
        tranco_path=None,
        http_fetcher=lambda url, t: HttpFetchResult(
            html="<html><body><a href='/a'>A</a></body></html>", redirect_count=0, final_url=url
        ),
        tls_checker=lambda host, port, t: TlsProbeResult(has_tls=True, trusted_issuer=True, cert_age_days=300),
        dns_resolver=lambda host, t: True,
        whois_lookup=lambda host, t: {
            "domain_name": host,
            "creation_date": now - timedelta(days=800),
            "expiration_date": now + timedelta(days=400),
        },
    )

    api_db_url = f"sqlite:///{(tmp_path / 'api_phase4.db').as_posix()}"
    settings = Settings(
        database_url=api_db_url,
        models_dir=models_dir,
        extraction_budget_s=1.0,
        tranco_path=None,
        blocklist_path=None,
        retrain_min_new_labels=1,
        retrain_max_f1_drop=0.05,
    )
    app = create_app(settings, extractor=fake_extractor)
    app.state.retrainer.splits_loader = lambda: splits
    client = TestClient(app)

    try:
        # 1. Ingest an unlabeled ambiguous URL
        url = "http://paypal-account.com/login"
        ingest_resp = client.post(
            "/api/v1/ingest",
            json={
                "url": url,
                "tier1_features": extract_lexical_features(url),
                "tier1_probability": 0.50,
                "tier1_model_version": "v1",
                "user_reported": False,
            },
        )
        assert ingest_resp.status_code == 200
        scan_id = ingest_resp.json()["scan_id"]

        # 2. Label the event via Phase 4 feedback endpoint
        assert client.post("/api/v1/events/9999/label", json={"label": 1}).status_code == 404
        assert client.post(f"/api/v1/events/{scan_id}/label", json={"label": 2}).status_code == 422

        lbl_resp = client.post(
            f"/api/v1/events/{scan_id}/label",
            json={"label": 1, "label_source": "analyst_feedback"},
        )
        assert lbl_resp.status_code == 200
        assert lbl_resp.json()["new_labeled_since_retrain"] == 1

        status_before = client.get("/api/v1/retrain/status").json()
        assert status_before["ready_for_retrain"] is True
        assert status_before["tier1_active_version"] == "v1"

        # 3. Trigger retraining with stream split via HTTP
        retrain_resp = client.post(
            "/api/v1/retrain",
            json={"force": True, "include_stream_split": True},
        )
        assert retrain_resp.status_code == 200
        rbody = retrain_resp.json()
        assert rbody["status"] == "promoted"
        assert rbody["promoted"] is True
        assert rbody["candidate_version"] == "v2"
        assert rbody["extra_stream_samples"] == splits.stream.num_samples

        # 4. Verify models list, health, and Tier 1 OTA sync to v2
        models_list = client.get("/api/v1/models").json()
        active_versions = {(m["tier"], m["version"]) for m in models_list if m["is_active"]}
        assert active_versions == {("tier1", "v2"), ("tier2", "v2")}
        assert client.get("/api/v1/health").json()["tier2_active_version"] == "v2"

        edge_dir = tmp_path / "edge_models"
        edge_dir.mkdir()
        edge_v1 = edge_dir / "tier1_v1.onnx"
        shutil.copy2(models_dir / "tier1_v1.onnx", edge_v1)
        edge = Tier1EdgeClient(
            edge_v1,
            tier2_url="http://testserver",
            http_client=client,
            queue_path=tmp_path / "queue.json",
            models_dir=edge_dir,
        )
        assert edge.sync_model() == {"updated": True, "previous_version": "v1", "version": "v2"}
        assert edge.model_version == "v2"
    finally:
        app.state.engine.dispose()


def test_run_continual_retrain_cli_script(retrain_env, capsys, monkeypatch):
    import scripts.run_continual_retrain as retrain_script

    splits = retrain_env["splits"]
    monkeypatch.setattr(retrain_script, "ContinualRetrainer", lambda sf, mdir, **kw: ContinualRetrainer(
        sf, mdir, splits_loader=lambda: splits, **kw
    ))

    settings = Settings(
        database_url=retrain_env["db_url"],
        models_dir=retrain_env["models_dir"],
        tranco_path=None,
        blocklist_path=None,
    )
    rc = retrain_cli_main(["--include-stream", "--force", "--json"], settings=settings)
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "promoted"
    assert payload["candidate_version"] == "v2"
