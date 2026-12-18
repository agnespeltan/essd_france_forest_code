"""Shared command-line pieces of the numbered scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def parser(doc: str, window: bool = True, rows: bool = False) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    if window:
        p.add_argument("--window", type=int, nargs=4, metavar=("ROW0", "COL0", "HEIGHT", "WIDTH"),
                       help="30 m window (outputs in window_ROW0_COL0/ of each folder)")
    if rows:
        p.add_argument("--rows", type=int, default=600, help="30 m rows per strip")
    return p


def window(a) -> tuple | None:
    return tuple(a.window) if a.window else None
