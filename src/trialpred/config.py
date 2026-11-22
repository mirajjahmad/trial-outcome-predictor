"""Paths and constants. Override the data directory with TRIALPRED_DATA_DIR."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("TRIALPRED_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
DB_PATH = DATA_DIR / "trialpred.db"

USER_AGENT = "trialpred-research/0.1 (open-source research tool)"

DISCLAIMER = (
    "Research tool only - not financial or medical advice. "
    "Probabilities are model estimates from public data and can be wrong."
)
