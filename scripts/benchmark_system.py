"""End-to-end system benchmarking suite for Knight of the Site (`scripts/benchmark_system.py`).

Measures and saves quantitative results + publication-ready figures into `reports/`:
  1. Model accuracy, F1, precision, recall, FPR, and artifact sizes (`v1` vs `v2` continual retrain).
  2. Confidence-gate threshold sweep showing edge resolution rate (bandwidth saved) vs. two-tier F1/accuracy.
  3. Micro-benchmarks for lexical extraction, ONNX Runtime inference, Tier 2 RandomForest scoring,
     and full FastAPI ingestion latency (p50/p95/p99).

Usage:
    python scripts/benchmark_system.py
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any, Sequence

from fastapi.testclient import TestClient
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import onnxruntime as ort  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.data_loader import DEFAULT_TIER1_URLS_PATH, PhishingDatasetSplits, load_stratified_splits  # noqa: E402
from shared.feature_schema import ALL_FEATURES, TIER1_FEATURES, TIER2_HEAVY_FEATURES  # noqa: E402
from shared.lexical_extractor import extract_lexical_features  # noqa: E402
from shared.model_training import evaluate_binary, export_tier1_onnx, train_tier1_model, train_tier2_model  # noqa: E402
from tier2_cloud.app import create_app  # noqa: E402
from tier2_cloud.config import Settings  # noqa: E402
from tier2_cloud.db import init_db, make_engine  # noqa: E402
from tier2_cloud.heavy_extractor import HeavyFeatureExtractor, HttpFetchResult, TlsProbeResult  # noqa: E402
from tier2_cloud.model_registry import bootstrap_models  # noqa: E402
from tier2_cloud.retrainer import ContinualRetrainer  # noqa: E402
from tier2_cloud.scoring import Tier2Scorer  # noqa: E402

DEFAULT_THRESHOLDS: list[tuple[float, float]] = [
    (0.50, 0.50),   # 100% edge-only
    (0.45, 0.55),
    (0.40, 0.60),
    (0.35, 0.65),   # system default
    (0.25, 0.75),
    (0.15, 0.85),
    (0.05, 0.95),
    (-1.00, 2.00),  # 100% cloud-only
]


def latency_stats(samples_ms: list[float]) -> dict[str, float]:
    """Compute summary latency percentiles (in milliseconds)."""
    arr = np.asarray(samples_ms, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def load_sample_urls(csv_path: Path = DEFAULT_TIER1_URLS_PATH, limit: int = 500) -> list[str]:
    """Sample a balanced set of real benign & phishing URLs from `tier1_urls.csv`."""
    if not csv_path.exists():
        return [
            "https://www.google.com/",
            "https://www.dlsu.edu.ph/",
            "http://paypal-account.com/login",
            "http://192.168.10.5:8080/paypal/login@verify//secure",
        ] * max(1, limit // 4)

    benign: list[str] = []
    phish: list[str] = []
    half = limit // 2
    with csv_path.open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            lbl = int(row["label"])
            if lbl == 0 and len(benign) < half:
                benign.append(row["url"])
            elif lbl == 1 and len(phish) < limit - half:
                phish.append(row["url"])
            if len(benign) >= half and len(phish) >= limit - half:
                break
    combined: list[str] = []
    for b, p in zip(benign, phish):
        combined.extend([b, p])
    combined.extend(benign[len(phish):])
    combined.extend(phish[len(benign):])
    return combined[:limit]


def benchmark_edge_latency(urls: Sequence[str], onnx_path: Path) -> dict[str, Any]:
    """Measure per-URL lexical feature extraction and ONNX Runtime inference latency."""
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    # Warm up ONNX runtime session
    warmup_vec = np.zeros((1, len(TIER1_FEATURES)), dtype=np.float32)
    for _ in range(10):
        session.run(None, {input_name: warmup_vec})

    extract_ms: list[float] = []
    infer_ms: list[float] = []
    total_ms: list[float] = []

    for url in urls:
        t0 = time.perf_counter()
        feats = extract_lexical_features(url)
        vec = np.asarray([[feats[name] for name in TIER1_FEATURES]], dtype=np.float32)
        t1 = time.perf_counter()
        session.run(None, {input_name: vec})
        t2 = time.perf_counter()

        e_ms = (t1 - t0) * 1000
        i_ms = (t2 - t1) * 1000
        extract_ms.append(e_ms)
        infer_ms.append(i_ms)
        total_ms.append(e_ms + i_ms)

    return {
        "lexical_extract": latency_stats(extract_ms),
        "onnx_inference": latency_stats(infer_ms),
        "total_edge": latency_stats(total_ms),
    }


def benchmark_cloud_scoring_latency(X_all: np.ndarray, joblib_path: Path, limit: int = 500) -> dict[str, Any]:
    """Measure Tier 2 30-feature RandomForest scoring latency via `Tier2Scorer`."""
    scorer = Tier2Scorer.from_joblib(joblib_path, version="v1")
    n = min(limit, len(X_all))
    rows = [
        (
            {name: int(X_all[i, ALL_FEATURES.index(name)]) for name in TIER1_FEATURES},
            {name: int(X_all[i, ALL_FEATURES.index(name)]) for name in TIER2_HEAVY_FEATURES},
        )
        for i in range(n)
    ]

    # Warm up
    for _ in range(5):
        scorer.score(*rows[0])

    times_ms: list[float] = []
    for t1_f, t2_f in rows:
        t0 = time.perf_counter()
        scorer.score(t1_f, t2_f)
        times_ms.append((time.perf_counter() - t0) * 1000)

    return latency_stats(times_ms)


def benchmark_http_ingest_latency(
    urls: Sequence[str],
    models_dir: Path,
    *,
    n_requests: int = 100,
) -> dict[str, Any]:
    """Measure full Tier 2 FastAPI `/api/v1/ingest` round-trip latency with deterministic probes."""
    now = datetime.now(timezone.utc)
    fake_html = "<html><head><link rel='icon' href='/fav.ico'></head><body><a href='/a'>A</a></body></html>"
    extractor = HeavyFeatureExtractor(
        budget_s=1.0,
        blocklist_path=None,
        tranco_path=None,
        http_fetcher=lambda u, t: HttpFetchResult(html=fake_html, redirect_count=0, final_url=u),
        tls_checker=lambda h, p, t: TlsProbeResult(has_tls=True, trusted_issuer=True, cert_age_days=400),
        dns_resolver=lambda h, t: True,
        whois_lookup=lambda h, t: {
            "domain_name": h,
            "creation_date": now - timedelta(days=900),
            "expiration_date": now + timedelta(days=365),
        },
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        local_models = tmp / "models"
        local_models.mkdir()
        shutil.copy2(models_dir / "tier1_v1.onnx", local_models / "tier1_v1.onnx")
        shutil.copy2(models_dir / "tier2_v1.joblib", local_models / "tier2_v1.joblib")

        settings = Settings(
            database_url=f"sqlite:///{(tmp / 'bench_t2.db').as_posix()}",
            models_dir=local_models,
            extraction_budget_s=1.0,
            tranco_path=None,
            blocklist_path=None,
        )
        app = create_app(settings, extractor=extractor)
        client = TestClient(app)
        times_ms: list[float] = []
        try:
            sample_urls = list(urls[:n_requests])
            # Warm up
            first_feats = extract_lexical_features(sample_urls[0])
            client.post(
                "/api/v1/ingest",
                json={
                    "url": sample_urls[0],
                    "tier1_features": first_feats,
                    "tier1_probability": 0.5,
                    "tier1_model_version": "v1",
                    "user_reported": False,
                },
            )
            for u in sample_urls:
                feats = extract_lexical_features(u)
                payload = {
                    "url": u,
                    "tier1_features": feats,
                    "tier1_probability": 0.5,
                    "tier1_model_version": "v1",
                    "user_reported": False,
                }
                t0 = time.perf_counter()
                resp = client.post("/api/v1/ingest", json=payload)
                elapsed = (time.perf_counter() - t0) * 1000
                if resp.status_code != 200:
                    raise RuntimeError(f"Benchmark ingest failed: {resp.status_code} {resp.text}")
                times_ms.append(elapsed)
        finally:
            app.state.engine.dispose()

    return latency_stats(times_ms)


def evaluate_gate_sweep(
    p_tier1: np.ndarray,
    y_tier2_pred: np.ndarray,
    y_true: np.ndarray,
    thresholds: Sequence[tuple[float, float]] = DEFAULT_THRESHOLDS,
    *,
    edge_mean_ms: float = 0.25,
    cloud_mean_ms: float = 15.0,
) -> list[dict[str, Any]]:
    """Evaluate local resolution rate vs. combined two-tier accuracy/F1 across gate thresholds."""
    t1_pred = (p_tier1 >= 0.5).astype(np.int64)
    rows: list[dict[str, Any]] = []

    for low, high in thresholds:
        if low == high:
            # Edge-only special case (0.50, 0.50): every URL resolves locally
            confident = np.ones_like(p_tier1, dtype=bool)
            label = "Edge-Only"
        elif low < 0.0 or high > 1.0:
            # Cloud-only special case: every URL escalates to Tier 2
            confident = np.zeros_like(p_tier1, dtype=bool)
            label = "Cloud-Only"
        else:
            confident = (p_tier1 <= low) | (p_tier1 >= high)
            label = f"[{low:.2f}, {high:.2f}]"

        combined_pred = np.where(confident, t1_pred, y_tier2_pred)
        metrics = evaluate_binary(y_true, combined_pred)
        local_rate = float(np.mean(confident))
        escalation_rate = 1.0 - local_rate
        local_acc = float(np.mean(t1_pred[confident] == y_true[confident])) if np.any(confident) else 0.0
        weighted_latency_ms = edge_mean_ms + escalation_rate * cloud_mean_ms

        rows.append({
            "low_thresh": low,
            "high_thresh": high,
            "label": label,
            "local_resolution_rate": local_rate,
            "escalation_rate": escalation_rate,
            "bandwidth_saved_pct": local_rate * 100.0,
            "local_accuracy": local_acc,
            "weighted_mean_latency_ms": weighted_latency_ms,
            **metrics,
        })
    return rows


def benchmark_continual_retraining(
    splits: PhishingDatasetSplits,
    models_dir: Path,
) -> dict[str, Any]:
    """Run an isolated v1 -> v2 continual retraining benchmark using the 15% stream pool."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        bench_models = tmp / "models"
        bench_models.mkdir()

        t1_v1_path = models_dir / "tier1_v1.onnx"
        t2_v1_path = models_dir / "tier2_v1.joblib"
        if t1_v1_path.exists():
            shutil.copy2(t1_v1_path, bench_models / "tier1_v1.onnx")
        else:
            export_tier1_onnx(train_tier1_model(splits.train), bench_models / "tier1_v1.onnx", version="v1")

        if t2_v1_path.exists():
            shutil.copy2(t2_v1_path, bench_models / "tier2_v1.joblib")
        else:
            joblib.dump(train_tier2_model(splits.train), bench_models / "tier2_v1.joblib", compress=3)

        engine = make_engine(f"sqlite:///{(tmp / 'retrain_bench.db').as_posix()}")
        try:
            sf = init_db(engine)
            bootstrap_models(sf, bench_models)
            retrainer = ContinualRetrainer(
                sf,
                bench_models,
                splits_loader=lambda: splits,
                min_new_labels=1,
            )
            result = retrainer.retrain(
                trigger="benchmark",
                include_stream_split=True,
                force=True,
            )
            v1_t1_bytes = (bench_models / "tier1_v1.onnx").stat().st_size
            v1_t2_bytes = (bench_models / "tier2_v1.joblib").stat().st_size
            v2_t1_bytes = (bench_models / "tier1_v2.onnx").stat().st_size
            v2_t2_bytes = (bench_models / "tier2_v2.joblib").stat().st_size

            # Evaluate ONNX probabilities for gate sweep on v1 and v2
            sess_v1 = ort.InferenceSession(str(bench_models / "tier1_v1.onnx"), providers=["CPUExecutionProvider"])
            _, proba_t1_v1 = sess_v1.run(None, {sess_v1.get_inputs()[0].name: splits.test.X_tier1.astype(np.float32)})
            p_t1_v1 = np.asarray(proba_t1_v1)[:, 1]
            t2_v1_pred = joblib.load(bench_models / "tier2_v1.joblib").predict(splits.test.X_all)

            sess_v2 = ort.InferenceSession(str(bench_models / "tier1_v2.onnx"), providers=["CPUExecutionProvider"])
            _, proba_t1_v2 = sess_v2.run(None, {sess_v2.get_inputs()[0].name: splits.test.X_tier1.astype(np.float32)})
            p_t1_v2 = np.asarray(proba_t1_v2)[:, 1]
            t2_v2_pred = joblib.load(bench_models / "tier2_v2.joblib").predict(splits.test.X_all)
        finally:
            engine.dispose()

    return {
        "retrain_result": result.to_dict(),
        "artifact_sizes": {
            "tier1_v1_bytes": v1_t1_bytes,
            "tier1_v2_bytes": v2_t1_bytes,
            "tier2_v1_bytes": v1_t2_bytes,
            "tier2_v2_bytes": v2_t2_bytes,
            "tier2_to_tier1_ratio": round(v1_t2_bytes / max(1, v1_t1_bytes), 1),
        },
        "test_predictions": {
            "p_t1_v1": p_t1_v1,
            "t2_v1_pred": t2_v1_pred,
            "p_t1_v2": p_t1_v2,
            "t2_v2_pred": t2_v2_pred,
        },
    }


def generate_plots(results: dict[str, Any], out_dir: Path) -> list[Path]:
    """Generate 3 publication-ready PNG figures for the ACM conference report."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []
    plt.rcParams.update({"figure.dpi": 160, "font.size": 10})

    # Figure 1: Confidence-gate tradeoff (Bandwidth Saved / Edge Resolution vs Two-Tier F1 & Accuracy)
    sweep = results["gate_sweep_v1"]
    labels = [r["label"] for r in sweep]
    edge_pct = [r["bandwidth_saved_pct"] for r in sweep]
    f1_pct = [r["f1"] * 100.0 for r in sweep]
    acc_pct = [r["accuracy"] * 100.0 for r in sweep]

    fig, ax1 = plt.subplots(figsize=(8.2, 4.4))
    x = np.arange(len(labels))
    bars = ax1.bar(x, edge_pct, width=0.52, color="#38bdf8", alpha=0.82, label="Edge Resolution / Bandwidth Saved (%)")
    ax1.set_ylabel("Edge Resolution Rate (%)", color="#0284c7")
    ax1.set_ylim(0, 112)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=15, ha="right")
    ax1.set_xlabel("Confidence Gate Interval [low, high]")

    for idx, bar in enumerate(bars):
        if labels[idx] == "[0.35, 0.65]":
            bar.set_color("#0284c7")
            bar.set_edgecolor("#0f172a")
            bar.set_linewidth(1.5)

    ax2 = ax1.twinx()
    ax2.plot(x, acc_pct, marker="o", color="#10b981", linewidth=2.2, label="Two-Tier Accuracy (%)")
    ax2.plot(x, f1_pct, marker="s", linestyle="--", color="#f59e0b", linewidth=2.0, label="Two-Tier F1-Score (%)")
    ax2.set_ylabel("Classification Score (%)", color="#047857")
    ax2.set_ylim(60, 102)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(
        lines1 + lines2,
        labels1 + labels2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.26),
        ncol=3,
        fontsize=8.5,
        framealpha=0.95,
    )
    plt.title("Confidence Gate Tradeoff: Local Offload vs. Two-Tier Accuracy (Holdout N=1,659)")
    fig.tight_layout()
    fig1 = out_dir / "fig1_gate_tradeoff.png"
    fig.savefig(fig1)
    plt.close(fig)
    generated.append(fig1)

    # Figure 2: Latency Breakdown (Mean & P95 across pipeline stages)
    edge = results["edge_latency"]
    cloud_score = results["cloud_scoring_latency"]
    http_ingest = results["http_ingest_latency"]
    stages = [
        "Tier 1 Lexical\nExtraction",
        "Tier 1 ONNX\nInference",
        "Tier 1 Total\nEdge Check",
        "Tier 2 RF\nScoring",
        "Tier 2 HTTP\nIngest (Mock Probes)",
    ]
    means = [
        edge["lexical_extract"]["mean_ms"],
        edge["onnx_inference"]["mean_ms"],
        edge["total_edge"]["mean_ms"],
        cloud_score["mean_ms"],
        http_ingest["mean_ms"],
    ]
    p95s = [
        edge["lexical_extract"]["p95_ms"],
        edge["onnx_inference"]["p95_ms"],
        edge["total_edge"]["p95_ms"],
        cloud_score["p95_ms"],
        http_ingest["p95_ms"],
    ]

    fig, ax = plt.subplots(figsize=(8.0, 4.2))
    sx = np.arange(len(stages))
    w = 0.35
    ax.bar(sx - w / 2, means, width=w, color="#0ea5e9", label="Mean (ms)")
    ax.bar(sx + w / 2, p95s, width=w, color="#f97316", label="P95 (ms)")
    ax.set_yscale("log")
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_xticks(sx)
    ax.set_xticklabels(stages)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for i, (m, p) in enumerate(zip(means, p95s)):
        ax.text(i - w / 2, m * 1.15, f"{m:.2f}", ha="center", va="bottom", fontsize=7.5)
        ax.text(i + w / 2, p * 1.15, f"{p:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.legend()
    plt.title("Per-Stage Latency Comparison: Tier 1 Edge vs. Tier 2 Cloud")
    fig.tight_layout()
    fig2 = out_dir / "fig2_latency_comparison.png"
    fig.savefig(fig2)
    plt.close(fig)
    generated.append(fig2)

    # Figure 3: Continual Retraining (v1 vs v2) on Held-Out Test Split
    retrain = results["continual_retraining"]
    b_t1 = retrain["baseline_metrics"]["tier1"]
    c_t1 = retrain["candidate_metrics"]["tier1"]
    b_t2 = retrain["baseline_metrics"]["tier2"]
    c_t2 = retrain["candidate_metrics"]["tier2"]

    metric_keys = ["accuracy", "precision", "recall", "f1"]
    metric_labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    mx = np.arange(len(metric_keys))
    bw = 0.19

    fig, ax = plt.subplots(figsize=(8.4, 4.5))
    b1 = ax.bar(mx - 1.5 * bw, [b_t1[k] * 100 for k in metric_keys], width=bw, label="Tier 1 v1 (70% train)", color="#94a3b8")
    b2 = ax.bar(mx - 0.5 * bw, [c_t1[k] * 100 for k in metric_keys], width=bw, label="Tier 1 v2 (train + stream)", color="#38bdf8")
    b3 = ax.bar(mx + 0.5 * bw, [b_t2[k] * 100 for k in metric_keys], width=bw, label="Tier 2 v1 (70% train)", color="#64748b")
    b4 = ax.bar(mx + 1.5 * bw, [c_t2[k] * 100 for k in metric_keys], width=bw, label="Tier 2 v2 (train + stream)", color="#10b981")
    ax.set_ylim(45, 108)
    ax.set_ylabel("Score (%)")
    ax.set_xticks(mx)
    ax.set_xticklabels(metric_labels)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0)
    ax.legend(ncol=2, loc="upper left", fontsize=8.5)
    plt.title("Holdout Test Performance (N=1,659): Initial v1 vs. Continually Retrained v2")
    fig.tight_layout()
    fig3 = out_dir / "fig3_v1_vs_v2_continual_retraining.png"
    fig.savefig(fig3)
    plt.close(fig)
    generated.append(fig3)

    return generated


def render_markdown_summary(results: dict[str, Any]) -> str:
    """Render concise Markdown tables suitable for the ACM conference report."""
    ds = results["dataset_splits"]
    edge = results["edge_latency"]
    cloud = results["cloud_scoring_latency"]
    http_l = results["http_ingest_latency"]
    sizes = results["artifact_sizes"]
    retrain = results["continual_retraining"]
    b_t1 = retrain["baseline_metrics"]["tier1"]
    c_t1 = retrain["candidate_metrics"]["tier1"]
    b_t2 = retrain["baseline_metrics"]["tier2"]
    c_t2 = retrain["candidate_metrics"]["tier2"]

    lines = [
        "# Knight of the Site — System Benchmark Report",
        "",
        f"**Dataset:** UCI Phishing Websites + Real-URL Lexical Corpus (`N = {ds['total']}`: "
        f"`train = {ds['train']}`, `stream = {ds['stream']}`, `test = {ds['test']}`)",
        "",
        "## 1. Latency & Model Footprint",
        "",
        "| Component / Stage | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| Tier 1 Lexical Extraction (9 features) | {edge['lexical_extract']['mean_ms']:.3f} | {edge['lexical_extract']['p50_ms']:.3f} | {edge['lexical_extract']['p95_ms']:.3f} | {edge['lexical_extract']['p99_ms']:.3f} |",
        f"| Tier 1 ONNX Runtime Inference | {edge['onnx_inference']['mean_ms']:.3f} | {edge['onnx_inference']['p50_ms']:.3f} | {edge['onnx_inference']['p95_ms']:.3f} | {edge['onnx_inference']['p99_ms']:.3f} |",
        f"| **Tier 1 Total Local Edge Check** | **{edge['total_edge']['mean_ms']:.3f}** | **{edge['total_edge']['p50_ms']:.3f}** | **{edge['total_edge']['p95_ms']:.3f}** | **{edge['total_edge']['p99_ms']:.3f}** |",
        f"| Tier 2 RandomForest Scoring (30 features) | {cloud['mean_ms']:.3f} | {cloud['p50_ms']:.3f} | {cloud['p95_ms']:.3f} | {cloud['p99_ms']:.3f} |",
        f"| Tier 2 FastAPI `/api/v1/ingest` (mock network probes) | {http_l['mean_ms']:.3f} | {http_l['p50_ms']:.3f} | {http_l['p95_ms']:.3f} | {http_l['p99_ms']:.3f} |",
        "",
        f"- **Model Sizes:** `tier1_v1.onnx` = `{sizes['tier1_v1_bytes'] / 1024:.2f} KB` "
        f"(`tier1_v2.onnx` = `{sizes['tier1_v2_bytes'] / 1024:.2f} KB`, budget `< 100 KB`), "
        f"`tier2_v1.joblib` = `{sizes['tier2_v1_bytes'] / 1024:.1f} KB` "
        f"(cloud model is **{sizes['tier2_to_tier1_ratio']}x** larger than the OTA edge model).",
        "",
        "## 2. Confidence-Gate Threshold Sweep (Holdout Test Set, N=1,659)",
        "",
        "| Gate `[low, high]` | Edge Offload / Bandwidth Saved | Escalated (%) | Local Acc | Two-Tier Acc | Precision | Recall | F1-Score | FPR |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in results["gate_sweep_v1"]:
        tag = " **(default)**" if row["label"] == "[0.35, 0.65]" else ""
        lines.append(
            f"| `{row['label']}`{tag} | {row['bandwidth_saved_pct']:.1f}% | "
            f"{row['escalation_rate'] * 100:.1f}% | {row['local_accuracy']:.4f} | "
            f"{row['accuracy']:.4f} | {row['precision']:.4f} | {row['recall']:.4f} | "
            f"{row['f1']:.4f} | {row['fpr']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Continual Retraining Evaluation (`v1` vs `v2` on Holdout Test Set)",
        "",
        "| Model | Version | Training Samples | Accuracy | Precision | Recall | F1-Score | FPR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Tier 1 Edge (ONNX) | `v1` | {ds['train']} | {b_t1['accuracy']:.4f} | {b_t1['precision']:.4f} | {b_t1['recall']:.4f} | {b_t1['f1']:.4f} | {b_t1['fpr']:.4f} |",
        f"| Tier 1 Edge (ONNX) | `v2` | {ds['train'] + ds['stream']} | {c_t1['accuracy']:.4f} | {c_t1['precision']:.4f} | {c_t1['recall']:.4f} | {c_t1['f1']:.4f} | {c_t1['fpr']:.4f} |",
        f"| Tier 2 Cloud (RF) | `v1` | {ds['train']} | {b_t2['accuracy']:.4f} | {b_t2['precision']:.4f} | {b_t2['recall']:.4f} | {b_t2['f1']:.4f} | {b_t2['fpr']:.4f} |",
        f"| Tier 2 Cloud (RF) | `v2` | {ds['train'] + ds['stream']} | {c_t2['accuracy']:.4f} | {c_t2['precision']:.4f} | {c_t2['recall']:.4f} | {c_t2['f1']:.4f} | {c_t2['fpr']:.4f} |",
        "",
        "## 4. Generated Figures",
        "",
        "- `reports/fig1_gate_tradeoff.png`",
        "- `reports/fig2_latency_comparison.png`",
        "- `reports/fig3_v1_vs_v2_continual_retraining.png",
        "",
    ])
    return "\n".join(lines)


def run_benchmarks(
    *,
    models_dir: Path = PROJECT_ROOT / "models",
    out_dir: Path = PROJECT_ROOT / "reports",
    n_latency_urls: int = 500,
    n_http_requests: int = 100,
    write_plots: bool = True,
) -> dict[str, Any]:
    """Run all benchmarks and write JSON, Markdown, and PNG reports to `out_dir`."""
    splits = load_stratified_splits()
    urls = load_sample_urls(limit=n_latency_urls)

    retrain_bench = benchmark_continual_retraining(splits, models_dir)
    edge_latency = benchmark_edge_latency(urls, models_dir / "tier1_v1.onnx")
    cloud_latency = benchmark_cloud_scoring_latency(
        splits.test.X_all, models_dir / "tier2_v1.joblib", limit=n_latency_urls
    )
    http_latency = benchmark_http_ingest_latency(urls, models_dir, n_requests=n_http_requests)

    preds = retrain_bench["test_predictions"]
    gate_sweep_v1 = evaluate_gate_sweep(
        preds["p_t1_v1"],
        preds["t2_v1_pred"],
        splits.test.y,
        edge_mean_ms=edge_latency["total_edge"]["mean_ms"],
        cloud_mean_ms=http_latency["mean_ms"],
    )
    gate_sweep_v2 = evaluate_gate_sweep(
        preds["p_t1_v2"],
        preds["t2_v2_pred"],
        splits.test.y,
        edge_mean_ms=edge_latency["total_edge"]["mean_ms"],
        cloud_mean_ms=http_latency["mean_ms"],
    )

    results: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "dataset_splits": {
            "train": splits.train.num_samples,
            "stream": splits.stream.num_samples,
            "test": splits.test.num_samples,
            "total": splits.train.num_samples + splits.stream.num_samples + splits.test.num_samples,
        },
        "artifact_sizes": retrain_bench["artifact_sizes"],
        "edge_latency": edge_latency,
        "cloud_scoring_latency": cloud_latency,
        "http_ingest_latency": http_latency,
        "gate_sweep_v1": gate_sweep_v1,
        "gate_sweep_v2": gate_sweep_v2,
        "continual_retraining": retrain_bench["retrain_result"],
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "benchmark_results.json"
    md_path = out_dir / "benchmark_summary.md"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_summary(results), encoding="utf-8")
    if write_plots:
        generate_plots(results, out_dir)
    return results


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Knight of the Site system benchmarks.")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "reports")
    parser.add_argument("--n-latency-urls", type=int, default=500)
    parser.add_argument("--n-http-requests", type=int, default=100)
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    results = run_benchmarks(
        out_dir=args.out_dir,
        n_latency_urls=args.n_latency_urls,
        n_http_requests=args.n_http_requests,
        write_plots=not args.no_plots,
    )
    print(render_markdown_summary(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
