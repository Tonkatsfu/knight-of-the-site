"""Continual retraining pipeline for Tier 1 (ONNX) and Tier 2 (scikit-learn) models (`tier2_cloud/retrainer.py`).

Combines the initial training dataset with newly labeled `ScanEvent` telemetry (and optionally
the held-out 15% UCI streaming pool), trains candidate Tier 1 and Tier 2 models, validates them
against the held-out test split and ONNX size budget, and atomically promotes + hot-swaps
qualifying models so edge clients can pull them Over-The-Air (OTA).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Callable

import joblib
import numpy as np
import onnxruntime as ort
from sklearn.base import ClassifierMixin
from sqlalchemy import func, select
from sqlalchemy.orm import sessionmaker

from shared.data_loader import DatasetSplit, PhishingDatasetSplits, load_stratified_splits
from shared.feature_schema import merge_tier1_and_heavy_features
from shared.model_training import (
    MAX_TIER1_ONNX_BYTES,
    evaluate_binary,
    export_tier1_onnx,
    read_onnx_metadata,
    train_tier1_model,
    train_tier2_model,
)
from tier2_cloud.db import ModelVersion, RetrainRun, ScanEvent
from tier2_cloud.model_registry import get_active_model, register_model_artifact
from tier2_cloud.scoring import Tier2Scorer

_VERSION_NUM_RE = re.compile(r"^v(\d+)$")
_TIER_ARTIFACT_RE = re.compile(r"^(?:tier1|tier2)_v(\d+)\.(?:onnx|joblib)$")


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _version_int(version: str) -> int:
    match = _VERSION_NUM_RE.match(version)
    return int(match.group(1)) if match else 0


@dataclass(frozen=True)
class RetrainResult:
    """Outcome of a single continual retraining run."""

    run_id: int
    status: str  # "promoted" | "rejected" | "skipped" | "failed"
    promoted: bool
    trigger: str
    previous_version: str | None
    candidate_version: str | None
    base_samples: int
    db_labeled_samples: int
    extra_stream_samples: int
    new_labeled_since_last_retrain: int
    baseline_metrics: dict[str, dict[str, float]] | None
    candidate_metrics: dict[str, dict[str, float]] | None
    tier1_onnx_bytes: int | None
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def next_model_version(session_factory: sessionmaker, models_dir: str | Path) -> str:
    """Return the next synchronized `vN` version string higher than all DB and disk versions."""
    max_num = 0
    with session_factory() as session:
        versions = session.scalars(select(ModelVersion.version)).all()
        for ver in versions:
            max_num = max(max_num, _version_int(ver))

    mdir = Path(models_dir)
    if mdir.is_dir():
        for entry in mdir.iterdir():
            match = _TIER_ARTIFACT_RE.match(entry.name)
            if match:
                max_num = max(max_num, int(match.group(1)))

    return f"v{max_num + 1}"


def count_labeled_events(session_factory: sessionmaker) -> tuple[int, int, int | None]:
    """Return `(total_labeled, new_labeled_since_last_promoted_retrain, last_promoted_event_id)`."""
    with session_factory() as session:
        total_labeled = int(
            session.scalar(select(func.count(ScanEvent.id)).where(ScanEvent.label.is_not(None))) or 0
        )
        last_run = session.scalars(
            select(RetrainRun)
            .where(RetrainRun.promoted.is_(True))
            .order_by(RetrainRun.id.desc())
        ).first()
        cutoff_id = last_run.last_scan_event_id if last_run and last_run.last_scan_event_id else 0
        new_labeled = int(
            session.scalar(
                select(func.count(ScanEvent.id)).where(
                    ScanEvent.label.is_not(None),
                    ScanEvent.id > cutoff_id,
                )
            )
            or 0
        )
    return total_labeled, new_labeled, (cutoff_id or None)


def load_labeled_scan_events(session_factory: sessionmaker) -> tuple[np.ndarray, np.ndarray, int | None]:
    """Load labeled `ScanEvent` rows into `(X_30, y, max_scan_event_id)`."""
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    max_id: int | None = None

    with session_factory() as session:
        rows = session.scalars(
            select(ScanEvent).where(ScanEvent.label.is_not(None)).order_by(ScanEvent.id.asc())
        ).all()

    for row in rows:
        if row.label not in (0, 1):
            continue
        try:
            vec = merge_tier1_and_heavy_features(
                row.tier1_features, row.heavy_features, strict_domain=True
            )
        except (TypeError, ValueError):
            continue
        vectors.append(vec)
        labels.append(int(row.label))
        max_id = row.id

    if not vectors:
        return np.empty((0, 30), dtype=np.float32), np.empty((0,), dtype=np.int64), None
    return np.vstack(vectors), np.asarray(labels, dtype=np.int64), max_id


def _tier1_gate_metrics(
    p_phish: np.ndarray,
    y_true: np.ndarray,
    *,
    low_thresh: float = 0.35,
    high_thresh: float = 0.65,
) -> dict[str, float]:
    preds = (p_phish >= 0.5).astype(np.int64)
    metrics = evaluate_binary(y_true, preds)
    confident = (p_phish <= low_thresh) | (p_phish >= high_thresh)
    metrics["local_resolution_rate"] = float(np.mean(confident)) if len(confident) else 0.0
    metrics["local_accuracy"] = (
        float(np.mean(preds[confident] == y_true[confident])) if np.any(confident) else 0.0
    )
    return metrics


def evaluate_models_on_split(
    tier1_model: ClassifierMixin,
    tier2_model: ClassifierMixin,
    test_split: DatasetSplit,
) -> dict[str, dict[str, float]]:
    """Evaluate fitted Tier 1 and Tier 2 sklearn estimators on a test split."""
    p_t1 = tier1_model.predict_proba(test_split.X_tier1)[:, 1]
    t1_metrics = _tier1_gate_metrics(p_t1, test_split.y)

    t2_pred = tier2_model.predict(test_split.X_all)
    t2_metrics = evaluate_binary(test_split.y, t2_pred)
    return {"tier1": t1_metrics, "tier2": t2_metrics}


def _evaluate_active_baseline(
    session_factory: sessionmaker,
    models_dir: Path,
    test_split: DatasetSplit,
) -> tuple[str | None, dict[str, dict[str, float]]]:
    """Compute or load holdout test metrics for the currently active Tier 1 and Tier 2 models."""
    t1_rec = get_active_model(session_factory, "tier1")
    t2_rec = get_active_model(session_factory, "tier2")

    t1_session = ort.InferenceSession(str(models_dir / t1_rec.filename), providers=["CPUExecutionProvider"])
    input_name = t1_session.get_inputs()[0].name
    _, proba_t1 = t1_session.run(None, {input_name: test_split.X_tier1.astype(np.float32)})
    t1_metrics = _tier1_gate_metrics(np.asarray(proba_t1)[:, 1], test_split.y)

    t2_model = joblib.load(models_dir / t2_rec.filename)
    t2_pred = t2_model.predict(test_split.X_all)
    t2_metrics = evaluate_binary(test_split.y, t2_pred)

    return t1_rec.version, {"tier1": t1_metrics, "tier2": t2_metrics}


def _combine_splits(parts: list[DatasetSplit]) -> DatasetSplit:
    non_empty = [p for p in parts if p.num_samples > 0]
    if not non_empty:
        return DatasetSplit(
            X_all=np.empty((0, 30), dtype=np.float32),
            y=np.empty((0,), dtype=np.int64),
        )
    X = np.vstack([p.X_all.astype(np.float32) for p in non_empty])
    y = np.concatenate([p.y.astype(np.int64) for p in non_empty])
    return DatasetSplit(X_all=X, y=y)


class ContinualRetrainer:
    """Thread-safe continual retraining coordinator for Tier 2 and Tier 1 OTA models."""

    def __init__(
        self,
        session_factory: sessionmaker,
        models_dir: str | Path,
        *,
        scorer: Tier2Scorer | None = None,
        splits_loader: Callable[[], PhishingDatasetSplits] = load_stratified_splits,
        min_new_labels: int = 25,
        max_f1_drop: float = 0.02,
        tier1_trainer: Callable[[DatasetSplit], ClassifierMixin] = train_tier1_model,
        tier2_trainer: Callable[[DatasetSplit], ClassifierMixin] = train_tier2_model,
    ) -> None:
        self.session_factory = session_factory
        self.models_dir = Path(models_dir)
        self.scorer = scorer
        self.splits_loader = splits_loader
        self.min_new_labels = min_new_labels
        self.max_f1_drop = max_f1_drop
        self._tier1_trainer = tier1_trainer
        self._tier2_trainer = tier2_trainer
        self._lock = threading.Lock()

    def should_auto_retrain(self) -> bool:
        _, new_labeled, _ = count_labeled_events(self.session_factory)
        return new_labeled >= self.min_new_labels

    def status(self, *, recent_limit: int = 10) -> dict[str, Any]:
        """Return current continual learning readiness and recent retrain history."""
        total_labeled, new_labeled, last_event_id = count_labeled_events(self.session_factory)
        active_t1 = get_active_model(self.session_factory, "tier1")
        active_t2 = get_active_model(self.session_factory, "tier2")

        with self.session_factory() as session:
            runs = session.scalars(
                select(RetrainRun).order_by(RetrainRun.id.desc()).limit(recent_limit)
            ).all()

        return {
            "tier1_active_version": active_t1.version,
            "tier2_active_version": active_t2.version,
            "labeled_events_total": total_labeled,
            "new_labeled_since_retrain": new_labeled,
            "last_retrained_scan_event_id": last_event_id,
            "min_new_labels": self.min_new_labels,
            "ready_for_retrain": new_labeled >= self.min_new_labels,
            "recent_runs": [
                {
                    "id": r.id,
                    "started_at": r.started_at.isoformat() if r.started_at else None,
                    "completed_at": r.completed_at.isoformat() if r.completed_at else None,
                    "trigger": r.trigger,
                    "status": r.status,
                    "promoted": r.promoted,
                    "previous_version": r.previous_version,
                    "candidate_version": r.candidate_version,
                    "base_samples": r.base_samples,
                    "db_labeled_samples": r.db_labeled_samples,
                    "extra_stream_samples": r.extra_stream_samples,
                    "metrics": r.metrics,
                    "reason": r.reason,
                }
                for r in runs
            ],
        }

    def _record_run(
        self,
        *,
        trigger: str,
        status: str,
        promoted: bool,
        previous_version: str | None,
        candidate_version: str | None,
        base_samples: int,
        db_labeled_samples: int,
        extra_stream_samples: int,
        last_scan_event_id: int | None,
        metrics: dict[str, Any] | None,
        reason: str,
        started_at: datetime,
    ) -> RetrainRun:
        run = RetrainRun(
            started_at=started_at,
            completed_at=_utcnow(),
            trigger=trigger,
            status=status,
            promoted=promoted,
            previous_version=previous_version,
            candidate_version=candidate_version,
            base_samples=base_samples,
            db_labeled_samples=db_labeled_samples,
            extra_stream_samples=extra_stream_samples,
            last_scan_event_id=last_scan_event_id,
            metrics=metrics,
            reason=reason,
        )
        with self.session_factory() as session:
            session.add(run)
            session.commit()
            session.refresh(run)
            return run

    def retrain(
        self,
        *,
        trigger: str = "manual",
        extra_split: DatasetSplit | None = None,
        include_stream_split: bool = False,
        include_base_train: bool = True,
        force: bool = False,
        force_promote: bool = False,
    ) -> RetrainResult:
        """Train candidate Tier 1 & Tier 2 models, validate against test split, and promote if passing."""
        with self._lock:
            started_at = _utcnow()
            _, new_labeled_count, _ = count_labeled_events(self.session_factory)
            X_db, y_db, max_event_id = load_labeled_scan_events(self.session_factory)

            splits = self.splits_loader()
            stream_part = extra_split if extra_split is not None else (
                splits.stream if include_stream_split else None
            )
            extra_count = stream_part.num_samples if stream_part is not None else 0
            base_count = splits.train.num_samples if include_base_train else 0
            prev_ver = get_active_model(self.session_factory, "tier1").version

            if not force and extra_count == 0 and new_labeled_count < self.min_new_labels:
                reason = (
                    f"Only {new_labeled_count} new labeled event(s) since last retrain "
                    f"(minimum required: {self.min_new_labels})."
                )
                run = self._record_run(
                    trigger=trigger,
                    status="skipped",
                    promoted=False,
                    previous_version=prev_ver,
                    candidate_version=None,
                    base_samples=base_count,
                    db_labeled_samples=len(y_db),
                    extra_stream_samples=0,
                    last_scan_event_id=max_event_id,
                    metrics=None,
                    reason=reason,
                    started_at=started_at,
                )
                return RetrainResult(
                    run_id=run.id,
                    status="skipped",
                    promoted=False,
                    trigger=trigger,
                    previous_version=prev_ver,
                    candidate_version=None,
                    base_samples=base_count,
                    db_labeled_samples=len(y_db),
                    extra_stream_samples=0,
                    new_labeled_since_last_retrain=new_labeled_count,
                    baseline_metrics=None,
                    candidate_metrics=None,
                    tier1_onnx_bytes=None,
                    reason=reason,
                )

            parts: list[DatasetSplit] = []
            if include_base_train:
                parts.append(splits.train)
            if len(y_db) > 0:
                parts.append(DatasetSplit(X_all=X_db, y=y_db))
            if stream_part is not None and stream_part.num_samples > 0:
                parts.append(stream_part)

            combined = _combine_splits(parts)
            if combined.num_samples < 2 or len(np.unique(combined.y)) < 2:
                reason = "Combined training dataset must contain at least 2 samples across both classes."
                run = self._record_run(
                    trigger=trigger,
                    status="failed",
                    promoted=False,
                    previous_version=prev_ver,
                    candidate_version=None,
                    base_samples=base_count,
                    db_labeled_samples=len(y_db),
                    extra_stream_samples=extra_count,
                    last_scan_event_id=max_event_id,
                    metrics=None,
                    reason=reason,
                    started_at=started_at,
                )
                return RetrainResult(
                    run_id=run.id,
                    status="failed",
                    promoted=False,
                    trigger=trigger,
                    previous_version=prev_ver,
                    candidate_version=None,
                    base_samples=base_count,
                    db_labeled_samples=len(y_db),
                    extra_stream_samples=extra_count,
                    new_labeled_since_last_retrain=new_labeled_count,
                    baseline_metrics=None,
                    candidate_metrics=None,
                    tier1_onnx_bytes=None,
                    reason=reason,
                )

            prev_ver, baseline_metrics = _evaluate_active_baseline(
                self.session_factory, self.models_dir, splits.test
            )
            candidate_ver = next_model_version(self.session_factory, self.models_dir)

            tier1_model = self._tier1_trainer(combined)
            tier2_model = self._tier2_trainer(combined)
            candidate_metrics = evaluate_models_on_split(tier1_model, tier2_model, splits.test)

            t1_drop = baseline_metrics["tier1"]["f1"] - candidate_metrics["tier1"]["f1"]
            t2_drop = baseline_metrics["tier2"]["f1"] - candidate_metrics["tier2"]["f1"]
            if not force_promote and (t1_drop > self.max_f1_drop or t2_drop > self.max_f1_drop):
                reason = (
                    f"Quality gate rejected {candidate_ver}: F1 drop exceeded tolerance "
                    f"({self.max_f1_drop:.3f}): tier1_drop={t1_drop:.4f}, tier2_drop={t2_drop:.4f}."
                )
                return self._reject_run(
                    trigger=trigger,
                    prev_ver=prev_ver,
                    candidate_ver=candidate_ver,
                    base_count=base_count,
                    db_count=len(y_db),
                    extra_count=extra_count,
                    max_event_id=max_event_id,
                    new_labeled_count=new_labeled_count,
                    baseline_metrics=baseline_metrics,
                    candidate_metrics=candidate_metrics,
                    onnx_bytes=None,
                    reason=reason,
                    started_at=started_at,
                )

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_path = Path(tmpdir)
                staged_t1 = tmp_path / f"tier1_{candidate_ver}.onnx"
                staged_t2 = tmp_path / f"tier2_{candidate_ver}.joblib"
                export_tier1_onnx(tier1_model, staged_t1, version=candidate_ver)
                joblib.dump(tier2_model, staged_t2, compress=3)

                onnx_bytes = staged_t1.stat().st_size
                meta = read_onnx_metadata(staged_t1)
                if meta.get("model_version") != candidate_ver:
                    reason = f"Staged ONNX metadata mismatch: expected {candidate_ver}, got {meta.get('model_version')}."
                    return self._reject_run(
                        trigger=trigger,
                        prev_ver=prev_ver,
                        candidate_ver=candidate_ver,
                        base_count=base_count,
                        db_count=len(y_db),
                        extra_count=extra_count,
                        max_event_id=max_event_id,
                        new_labeled_count=new_labeled_count,
                        baseline_metrics=baseline_metrics,
                        candidate_metrics=candidate_metrics,
                        onnx_bytes=onnx_bytes,
                        reason=reason,
                        started_at=started_at,
                    )

                if onnx_bytes > MAX_TIER1_ONNX_BYTES:
                    reason = f"Candidate Tier 1 ONNX exceeds {MAX_TIER1_ONNX_BYTES} B budget ({onnx_bytes} B)."
                    return self._reject_run(
                        trigger=trigger,
                        prev_ver=prev_ver,
                        candidate_ver=candidate_ver,
                        base_count=base_count,
                        db_count=len(y_db),
                        extra_count=extra_count,
                        max_event_id=max_event_id,
                        new_labeled_count=new_labeled_count,
                        baseline_metrics=baseline_metrics,
                        candidate_metrics=candidate_metrics,
                        onnx_bytes=onnx_bytes,
                        reason=reason,
                        started_at=started_at,
                    )

                self.models_dir.mkdir(parents=True, exist_ok=True)
                final_t1 = self.models_dir / f"tier1_{candidate_ver}.onnx"
                final_t2 = self.models_dir / f"tier2_{candidate_ver}.joblib"
                tmp_final_t1 = final_t1.with_suffix(".tmp")
                tmp_final_t2 = final_t2.with_suffix(".tmp")
                tmp_final_t1.write_bytes(staged_t1.read_bytes())
                tmp_final_t2.write_bytes(staged_t2.read_bytes())
                os.replace(tmp_final_t1, final_t1)
                os.replace(tmp_final_t2, final_t2)

            register_model_artifact(
                self.session_factory,
                tier="tier1",
                version=candidate_ver,
                path=final_t1,
                metrics=candidate_metrics["tier1"],
                activate=True,
            )
            register_model_artifact(
                self.session_factory,
                tier="tier2",
                version=candidate_ver,
                path=final_t2,
                metrics=candidate_metrics["tier2"],
                activate=True,
            )

            if self.scorer is not None:
                self.scorer.reload(tier2_model, version=candidate_ver)

            reason = (
                f"Promoted {candidate_ver} (Tier 1 F1={candidate_metrics['tier1']['f1']:.4f}, "
                f"Tier 2 F1={candidate_metrics['tier2']['f1']:.4f})."
            )
            combined_metrics = {
                "baseline": baseline_metrics,
                "candidate": candidate_metrics,
                "tier1_onnx_bytes": onnx_bytes,
            }
            run = self._record_run(
                trigger=trigger,
                status="promoted",
                promoted=True,
                previous_version=prev_ver,
                candidate_version=candidate_ver,
                base_samples=base_count,
                db_labeled_samples=len(y_db),
                extra_stream_samples=extra_count,
                last_scan_event_id=max_event_id,
                metrics=combined_metrics,
                reason=reason,
                started_at=started_at,
            )
            return RetrainResult(
                run_id=run.id,
                status="promoted",
                promoted=True,
                trigger=trigger,
                previous_version=prev_ver,
                candidate_version=candidate_ver,
                base_samples=base_count,
                db_labeled_samples=len(y_db),
                extra_stream_samples=extra_count,
                new_labeled_since_last_retrain=new_labeled_count,
                baseline_metrics=baseline_metrics,
                candidate_metrics=candidate_metrics,
                tier1_onnx_bytes=onnx_bytes,
                reason=reason,
            )

    def _reject_run(
        self,
        *,
        trigger: str,
        prev_ver: str | None,
        candidate_ver: str,
        base_count: int,
        db_count: int,
        extra_count: int,
        max_event_id: int | None,
        new_labeled_count: int,
        baseline_metrics: dict[str, dict[str, float]],
        candidate_metrics: dict[str, dict[str, float]],
        onnx_bytes: int | None,
        reason: str,
        started_at: datetime,
    ) -> RetrainResult:
        run = self._record_run(
            trigger=trigger,
            status="rejected",
            promoted=False,
            previous_version=prev_ver,
            candidate_version=candidate_ver,
            base_samples=base_count,
            db_labeled_samples=db_count,
            extra_stream_samples=extra_count,
            last_scan_event_id=max_event_id,
            metrics={
                "baseline": baseline_metrics,
                "candidate": candidate_metrics,
                "tier1_onnx_bytes": onnx_bytes,
            },
            reason=reason,
            started_at=started_at,
        )
        return RetrainResult(
            run_id=run.id,
            status="rejected",
            promoted=False,
            trigger=trigger,
            previous_version=prev_ver,
            candidate_version=candidate_ver,
            base_samples=base_count,
            db_labeled_samples=db_count,
            extra_stream_samples=extra_count,
            new_labeled_since_last_retrain=new_labeled_count,
            baseline_metrics=baseline_metrics,
            candidate_metrics=candidate_metrics,
            tier1_onnx_bytes=onnx_bytes,
            reason=reason,
        )
