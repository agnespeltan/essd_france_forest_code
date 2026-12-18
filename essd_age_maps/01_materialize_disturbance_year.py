#!/usr/bin/env python3
"""Latest disturbance year ≤ 2021 from the agent multilayer (forest mask: AGB = 0 is kept as age 0 when the
latest disturbance is in disturbance_keep_years, 2019–2021). Writes output_dir/rasters.disturbance_year
(latest_disturbance_year_le2021_30m.tif).

  python3 01_materialize_disturbance_year.py [--force]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cli import parser  # noqa: E402
from lib.config import load_config  # noqa: E402
from lib.raster.disturbance_year import ensure_disturbance_year, keep_max_year, keep_years  # noqa: E402


def main() -> None:
    p = parser(__doc__, window=False)
    p.add_argument("--force", action="store_true")
    a = p.parse_args()
    cfg = load_config(a.config)
    print(f"Keep window: {sorted(keep_years(cfg))} → materialize year <= {keep_max_year(cfg)}")
    print(f"Done: {ensure_disturbance_year(cfg, force=a.force or bool(cfg.get('force')))}")


if __name__ == "__main__":
    main()
