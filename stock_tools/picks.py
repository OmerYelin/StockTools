"""Discovered stocks promoted to daily tracking (written by discover.py, read by run_daily.py)."""
from __future__ import annotations

import json
import os

from . import config


def _path() -> str:
    return os.path.join(config.OUTPUT_DIR, "discovery_picks.json")


def load() -> list[dict]:
    try:
        with open(_path()) as fh:
            return json.load(fh).get("picks", [])
    except (OSError, ValueError):
        return []


def tickers() -> list[str]:
    return [p["ticker"] for p in load()]


def save(picks: list[dict]) -> None:
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(_path(), "w") as fh:
        json.dump({"picks": picks}, fh, indent=2, ensure_ascii=False, default=str)
