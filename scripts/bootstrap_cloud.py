"""Prepare gitignored runtime assets (`Training Dataset.arff`, `tier1_urls.csv`, `tier2_v1.joblib`)
when building or starting Tier 2 in a fresh cloud container.

Usage:
    python scripts/bootstrap_cloud.py
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import sys
import zipfile

import httpx

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from shared.data_loader import DEFAULT_ARFF_PATH, DEFAULT_TIER1_URLS_PATH  # noqa: E402
from tier2_cloud.config import DEFAULT_MODELS_DIR  # noqa: E402
from tier2_cloud.model_registry import ensure_tier1_model_file  # noqa: E402
from tier2_cloud.scoring import ensure_tier2_model_file  # noqa: E402

UCI_PHISHING_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/327/phishing+websites.zip"
)


def download_uci_arff(
    arff_path: Path = DEFAULT_ARFF_PATH,
    *,
    zip_url: str | None = None,
    timeout_s: float = 45.0,
) -> Path:
    """Download and extract `Training Dataset.arff` from the UCI ML Repository if missing."""
    if arff_path.exists():
        return arff_path

    url = zip_url or os.environ.get("TIER2_DATASET_ZIP_URL", UCI_PHISHING_ZIP_URL)
    arff_path.parent.mkdir(parents=True, exist_ok=True)

    resp = httpx.get(url, follow_redirects=True, timeout=timeout_s)
    resp.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        candidates = [
            name
            for name in zf.namelist()
            if name.lower().endswith("training dataset.arff")
        ]
        if not candidates:
            candidates = [name for name in zf.namelist() if name.lower().endswith(".arff")]
        if not candidates:
            raise FileNotFoundError(f"No .arff file found inside archive from {url}")
        arff_path.write_bytes(zf.read(candidates[0]))

    print(f"Downloaded ARFF dataset to {arff_path}")
    return arff_path


def bootstrap_cloud_assets(
    *,
    arff_path: Path = DEFAULT_ARFF_PATH,
    tier1_urls_path: Path = DEFAULT_TIER1_URLS_PATH,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> None:
    """Ensure datasets and initial v1 models exist for a fresh cloud deployment."""
    download_uci_arff(arff_path)

    if not tier1_urls_path.exists():
        try:
            from scripts.prepare_tier1_urls import build_tier1_urls_csv

            build_tier1_urls_csv(tier1_urls_path)
        except Exception as exc:
            print(
                f"Warning: could not fetch real-URL corpus ({exc}); "
                "continuing with ARFF lexical features only.",
                file=sys.stderr,
            )

    t1_path = ensure_tier1_model_file(models_dir, "v1")
    t2_path = ensure_tier2_model_file(models_dir, "v1")
    print(f"Cloud assets ready: {t1_path.name}, {t2_path.name}")


if __name__ == "__main__":
    bootstrap_cloud_assets()
