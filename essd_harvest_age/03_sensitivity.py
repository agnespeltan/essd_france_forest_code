#!/usr/bin/env python3
"""03 — Harvest-age sensitivity: tree weighting (W) and a hold-out test of the gap fill.

Writes harvest_age_sensitivity_weighting.csv (area-weighted means per weighting),
harvest_age_fill_holdout.csv (bias, RMSE, 95 % coverage per donor level) and
harvest_age_fill_holdout_cells.csv (per direct stratum).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.cli import parse_config  # noqa: E402
from lib.harvest_age.sensitivity import run_sensitivity  # noqa: E402

if __name__ == "__main__":
    cfg, _ = parse_config(__doc__)
    print("=== 03 harvest-age sensitivity ===")
    run_sensitivity(cfg)
