"""Run the Phase 4 continual retraining pipeline locally or via the Tier 2 HTTP API.

Usage:
    python scripts/run_continual_retrain.py --include-stream --force
    python scripts/run_continual_retrain.py --tier2-url http://localhost:8000 --include-stream
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tier2_cloud.config import Settings  # noqa: E402
from tier2_cloud.db import init_db, make_engine  # noqa: E402
from tier2_cloud.model_registry import bootstrap_models  # noqa: E402
from tier2_cloud.retrainer import ContinualRetrainer  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 continual retraining for Tier 1 ONNX and Tier 2 cloud models."
    )
    parser.add_argument(
        "--include-stream",
        action="store_true",
        help="Include the held-out 15%% UCI streaming pool alongside labeled ScanEvent rows.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Run retraining even if new labeled DB events are below the threshold.",
    )
    parser.add_argument(
        "--force-promote",
        action="store_true",
        help="Promote candidate models even if test F1 falls outside the tolerance window.",
    )
    parser.add_argument(
        "--tier2-url",
        default=None,
        help="Trigger retraining over HTTP against a running Tier 2 server instead of locally.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the RetrainResult payload as formatted JSON.",
    )
    return parser


def _print_summary(result: dict[str, Any]) -> None:
    print(f"Status:            {result['status']} (promoted={result['promoted']})")
    print(f"Previous version:  {result.get('previous_version')}")
    print(f"Candidate version: {result.get('candidate_version')}")
    print(
        f"Training samples:  base={result['base_samples']}  "
        f"db_labeled={result['db_labeled_samples']}  "
        f"stream={result['extra_stream_samples']}"
    )
    if result.get("tier1_onnx_bytes") is not None:
        print(f"Tier 1 ONNX size:  {result['tier1_onnx_bytes'] / 1024:.2f} KB")
    print(f"Reason:            {result['reason']}")

    baseline = result.get("baseline_metrics")
    candidate = result.get("candidate_metrics")
    if baseline and candidate:
        for tier in ("tier1", "tier2"):
            b = baseline[tier]
            c = candidate[tier]
            print(
                f"[{tier.upper()}] "
                f"F1: {b['f1']:.4f} -> {c['f1']:.4f} | "
                f"Acc: {b['accuracy']:.4f} -> {c['accuracy']:.4f} | "
                f"FPR: {b['fpr']:.4f} -> {c['fpr']:.4f}"
            )


def main(argv: Sequence[str] | None = None, *, settings: Settings | None = None) -> int:
    args = _build_parser().parse_args(argv)

    if args.tier2_url:
        payload = {
            "force": args.force,
            "include_stream_split": args.include_stream,
            "include_base_train": True,
            "force_promote": args.force_promote,
        }
        resp = httpx.post(
            f"{args.tier2_url.rstrip('/')}/api/v1/retrain",
            json=payload,
            timeout=60.0,
        )
        resp.raise_for_status()
        result = resp.json()
    else:
        cfg = settings or Settings.from_env()
        engine = make_engine(cfg.database_url)
        try:
            session_factory = init_db(engine)
            bootstrap_models(session_factory, cfg.models_dir)
            retrainer = ContinualRetrainer(
                session_factory,
                cfg.models_dir,
                min_new_labels=cfg.retrain_min_new_labels,
                max_f1_drop=cfg.retrain_max_f1_drop,
            )
            result = retrainer.retrain(
                trigger="cli",
                include_stream_split=args.include_stream,
                force=args.force,
                force_promote=args.force_promote,
            ).to_dict()
        finally:
            engine.dispose()

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        _print_summary(result)

    return 0 if result["status"] in {"promoted", "skipped"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
