from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_LIVE_RUNTIME_ROOT = (
    ROOT
    / "results"
    / "observed"
    / "batch_v1"
)
