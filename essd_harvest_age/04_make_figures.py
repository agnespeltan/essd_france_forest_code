#!/usr/bin/env python3
"""04 — Fig. 6, SI12, SI13 and the manuscript values (mean_harvest_age_manuscript_values.csv)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.cli import parse_config  # noqa: E402
from lib.figures.fig_harvest_age import make_figures  # noqa: E402

if __name__ == "__main__":
    cfg, args = parse_config(__doc__, lambda p: p.add_argument(
        "--figure-dir", type=Path, help="PNG folder (default: figure_dir in the config)"))
    print("=== 04 figures ===")
    make_figures(cfg, args.figure_dir)
