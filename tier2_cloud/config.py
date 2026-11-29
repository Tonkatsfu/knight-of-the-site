"""Tier 2 runtime settings, read from environment variables.

    TIER2_DATABASE_URL         SQLAlchemy URL. Falls back to DATABASE_URL (Render/Railway),
                               then SQLite file `tier2_cloud/tier2.db`.
                               Point at PostgreSQL in deployment, e.g.
                               postgresql+psycopg2://user:pass@db:5432/knight
    TIER2_MODELS_DIR           Directory holding tier1_vN.onnx / tier2_vN.joblib. Default: `models/`.
    TIER2_EXTRACTION_BUDGET_S  Hard wall-clock budget for heavy feature extraction. Default: 2.5 s,
                               chosen to fit inside the Tier 1 client's 3 s HTTP timeout.
    TIER2_TRANCO_PATH          Optional Tranco top-1M CSV (rank,domain) for the reputation features.
    TIER2_BLOCKLIST_PATH       URL corpus CSV (url,label) whose phishing hosts act as a threat feed.
    TIER2_RETRAIN_MIN_NEW_LABELS  Minimum new labeled events before automatic/unforced retrain (default: 25).
    TIER2_RETRAIN_MAX_F1_DROP     Max allowed F1 drop vs active baseline before rejecting promotion (default: 0.02).
    TIER2_AUTO_RETRAIN            Set to 1/true to auto-trigger retrain when labeled events reach threshold.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_DATABASE_URL = f"sqlite:///{(PROJECT_ROOT / 'tier2_cloud' / 'tier2.db').as_posix()}"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_EXTRACTION_BUDGET_S = 2.5
DEFAULT_TRANCO_PATH = PROJECT_ROOT / "phishing+websites" / "tranco_top1m.csv"
DEFAULT_BLOCKLIST_PATH = PROJECT_ROOT / "phishing+websites" / "tier1_urls.csv"
DEFAULT_RETRAIN_MIN_NEW_LABELS = 25
DEFAULT_RETRAIN_MAX_F1_DROP = 0.02


def _parse_bool_env(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def _normalize_database_url(url: str) -> str:
    """Normalize PaaS Postgres URLs (`postgres://` or `postgresql://`) for SQLAlchemy + psycopg2."""
    if url.startswith("postgres://"):
        return "postgresql+psycopg2://" + url[len("postgres://") :]
    if url.startswith("postgresql://"):
        return "postgresql+psycopg2://" + url[len("postgresql://") :]
    return url


@dataclass(frozen=True)
class Settings:
    database_url: str = DEFAULT_DATABASE_URL
    models_dir: Path = DEFAULT_MODELS_DIR
    extraction_budget_s: float = DEFAULT_EXTRACTION_BUDGET_S
    tranco_path: Path | None = DEFAULT_TRANCO_PATH
    blocklist_path: Path | None = DEFAULT_BLOCKLIST_PATH
    retrain_min_new_labels: int = DEFAULT_RETRAIN_MIN_NEW_LABELS
    retrain_max_f1_drop: float = DEFAULT_RETRAIN_MAX_F1_DROP
    auto_retrain: bool = False

    def __post_init__(self) -> None:
        if self.extraction_budget_s <= 0:
            raise ValueError(f"extraction_budget_s must be positive, got {self.extraction_budget_s}.")
        if self.retrain_min_new_labels < 1:
            raise ValueError(f"retrain_min_new_labels must be >= 1, got {self.retrain_min_new_labels}.")
        if not 0.0 <= self.retrain_max_f1_drop <= 1.0:
            raise ValueError(f"retrain_max_f1_drop must be in [0, 1], got {self.retrain_max_f1_drop}.")

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        raw_db_url = env.get("TIER2_DATABASE_URL") or env.get("DATABASE_URL") or DEFAULT_DATABASE_URL
        return cls(
            database_url=_normalize_database_url(raw_db_url),
            models_dir=Path(env.get("TIER2_MODELS_DIR", DEFAULT_MODELS_DIR)),
            extraction_budget_s=float(env.get("TIER2_EXTRACTION_BUDGET_S", DEFAULT_EXTRACTION_BUDGET_S)),
            tranco_path=Path(env.get("TIER2_TRANCO_PATH", DEFAULT_TRANCO_PATH)),
            blocklist_path=Path(env.get("TIER2_BLOCKLIST_PATH", DEFAULT_BLOCKLIST_PATH)),
            retrain_min_new_labels=int(
                env.get("TIER2_RETRAIN_MIN_NEW_LABELS", DEFAULT_RETRAIN_MIN_NEW_LABELS)
            ),
            retrain_max_f1_drop=float(
                env.get("TIER2_RETRAIN_MAX_F1_DROP", DEFAULT_RETRAIN_MAX_F1_DROP)
            ),
            auto_retrain=_parse_bool_env(env.get("TIER2_AUTO_RETRAIN"), default=False),
        )
