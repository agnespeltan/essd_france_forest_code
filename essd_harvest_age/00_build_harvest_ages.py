#!/usr/bin/env python3
"""00 — NFI harvest-age tables.

Trees harvested between the two NFI visits, aged from their own core (AGE13) + species
age to 1.30 m + 2.5 yr, aggregated by TFV × (national, GRECO, SER): trees, plots, mean,
median, SD, IQR, plot-clustered SE, final/partial-cut split, per-stem mean (W).
Also writes harvest_age_diagnostics_NFI.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.cli import parse_config  # noqa: E402
from lib.nfi.harvest_ages import build_harvest_ages  # noqa: E402

if __name__ == "__main__":
    cfg, _ = parse_config(__doc__)
    print("=== 00 NFI harvest-age tables ===")
    build_harvest_ages(cfg)
