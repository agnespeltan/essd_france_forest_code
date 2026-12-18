#!/usr/bin/env python3
"""30 m age of a curve-inversion map: largest integer age with q · S50(age) ≤ AGB, plateau clamp from the AGB
error. --map biomass (published, q from step 04; default), biomass_qcell (sensitivity, per-cell q from step s1) or biomass_q1
(sensitivity, q = 1). Needs step 03. Details: lib/gami_q/age30.py.

Outputs in the map's folder: forest_age_<map>_30m.tif (int16, −9999), forest_age_<map>_flags_30m.tif (uint8:
1 gap cell, 2 clamped (lower bound), 4 AGB ≥ q · asymptote, 8 no AGB / no q, 16 AGB = 0, 32 fallback TFV curve,
64 age > age_max_supported; 255 non-forest), forest_age_<map>_q_30m.tif (int32 q × 1000; not for biomass_q1),
forest_age_<map>_report.txt, forest_age_<map>_hist10.csv.

  python3 05_build_inversion_age.py --window 10000 16000 4096 4096
  python3 05_build_inversion_age.py                # biomass
  python3 05_build_inversion_age.py --map biomass_q1
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib import products  # noqa: E402
from lib.cli import parser, window  # noqa: E402
from lib.config import load_config  # noqa: E402
from lib.gami_q import age30  # noqa: E402


def main() -> None:
    p = parser(__doc__, rows=True)
    p.add_argument("--map", choices=products.INVERSIONS, default="biomass")
    a = p.parse_args()
    age30.build(load_config(a.config), window=window(a), rows=a.rows, key=a.map)


if __name__ == "__main__":
    main()
