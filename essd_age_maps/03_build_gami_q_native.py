#!/usr/bin/env python3
"""Raw site factor q and GAMI cell ages on the GAMI v3.1 native grid (~70 × 100 m), shared by the inversion maps.

q_c = median_i AGB_i / S50_i(A_c + Δ_G) over the cell's undisturbed forest pixels; S50 = P50 curve of the pixel's
TFV blended over its GRECO weights as in the bookkeeping. Details: lib/gami_q/native.py.

Output: Age_map_biomass/gami_q_native.tif (EPSG:4326 native sub-grid, float32 NaN; bands q, gami_age, agb_mean,
s50_mean, n_agb_px, n_forest_px, edge, dlnS50_dt, n_ref_px, q_sum_ratio), gami_q_native_report.txt/.csv.

  python3 03_build_gami_q_native.py --window 10000 16000 4096 4096
  python3 03_build_gami_q_native.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cli import parser, window  # noqa: E402
from lib.config import load_config  # noqa: E402
from lib.gami_q import native  # noqa: E402


def main() -> None:
    a = parser(__doc__, rows=True).parse_args()
    native.build(load_config(a.config), window=window(a), rows=a.rows)


if __name__ == "__main__":
    main()
