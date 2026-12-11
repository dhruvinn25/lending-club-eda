"""Paths used by the final-phase notebooks.

The cleaned table comes from Part A (lending_club_1st_draft.ipynb), which saves loans_clean.parquet at the repo
root. It is too large for git. Its location is resolved in this order:
  1. the LC_CLEAN_PARQUET environment variable
  2. "clean_parquet" in local_config.json at the repo root (gitignored, one per machine)
  3. loans_clean.parquet at the repo root
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "final-code and output"


def _local(key: str) -> str | None:
    local = ROOT / "local_config.json"
    if local.exists():
        return json.loads(local.read_text(encoding="utf-8-sig")).get(key)
    return None


def team_clean_parquet() -> Path:
    """The team's cleaned table from Part A: 776,276 finished loans × 76 columns."""
    env = os.environ.get("LC_CLEAN_PARQUET")
    if env:
        return Path(env)
    path = _local("clean_parquet")
    return Path(path) if path else ROOT / "loans_clean.parquet"
