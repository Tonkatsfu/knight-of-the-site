"""Unit tests for `scripts/benchmark_system.py`."""

from __future__ import annotations

import numpy as np

from scripts.benchmark_system import (
    evaluate_gate_sweep,
    generate_plots,
    latency_stats,
    render_markdown_summary,
)


def test_latency_stats_computes_percentiles():
    stats = latency_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["count"] == 5
    assert stats["mean_ms"] == 3.0
    assert stats["p50_ms"] == 3.0
    assert stats["min_ms"] == 1.0
    assert stats["max_ms"] == 5.0


def test_evaluate_gate_sweep_and_report_generation(tmp_path):
    p_t1 = np.array([0.05, 0.10, 0.50, 0.52, 0.90, 0.95], dtype=np.float32)
    t2_pred = np.array([0, 0, 1, 0, 1, 1], dtype=np.int64)
    y_true = np.array([0, 0, 1, 0, 1, 1], dtype=np.int64)

    sweep = evaluate_gate_sweep(
        p_t1,
        t2_pred,
        y_true,
        thresholds=[(0.50, 0.50), (0.35, 0.65), (-1.0, 2.0)],
        edge_mean_ms=0.2,
        cloud_mean_ms=10.0,
    )
    assert len(sweep) == 3
    assert sweep[0]["local_resolution_rate"] == 1.0
    assert abs(sweep[1]["local_resolution_rate"] - (4 / 6)) < 1e-6
    assert sweep[1]["accuracy"] == 1.0
    assert sweep[2]["local_resolution_rate"] == 0.0

    sample_metrics = {"accuracy": 0.9, "precision": 0.9, "recall": 0.9, "f1": 0.9, "fpr": 0.1}
    results = {
        "dataset_splits": {"train": 100, "stream": 20, "test": 20, "total": 140},
        "artifact_sizes": {
            "tier1_v1_bytes": 2048,
            "tier1_v2_bytes": 2100,
            "tier2_v1_bytes": 2048000,
            "tier2_v2_bytes": 2100000,
            "tier2_to_tier1_ratio": 1000.0,
        },
        "edge_latency": {
            "lexical_extract": latency_stats([0.1, 0.2]),
            "onnx_inference": latency_stats([0.05, 0.06]),
            "total_edge": latency_stats([0.15, 0.26]),
        },
        "cloud_scoring_latency": latency_stats([4.0, 5.0]),
        "http_ingest_latency": latency_stats([10.0, 12.0]),
        "gate_sweep_v1": sweep,
        "gate_sweep_v2": sweep,
        "continual_retraining": {
            "baseline_metrics": {"tier1": sample_metrics, "tier2": sample_metrics},
            "candidate_metrics": {"tier1": sample_metrics, "tier2": sample_metrics},
        },
    }

    md = render_markdown_summary(results)
    assert "Knight of the Site" in md
    assert "[0.35, 0.65]" in md

    figs = generate_plots(results, tmp_path)
    assert len(figs) == 3
    for fig in figs:
        assert fig.is_file() and fig.stat().st_size > 0
