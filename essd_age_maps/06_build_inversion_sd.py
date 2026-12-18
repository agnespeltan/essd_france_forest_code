#!/usr/bin/env python3
"""Age std of a curve-inversion map: σ = √(σ_curve² + σ_AGB²), from the curve bootstrap that redraws Δ_G
(gami_q.sd_bootstrap_csv) and the relative AGB-map error (gami_q.agb_rel_sd). --map biomass (default), biomass_qcell or biomass_q1;
needs that map's step 05 output. Details: lib/gami_q/sd.py.

Outputs next to the age map: forest_age_<map>_sd_30m.tif (int16 yr, −9999), forest_age_<map>_sd_flags_30m.tif
(uint8: 1 AGB upper side open, 2 curve upper side open, 4 no bootstrap draws, 255 no age),
forest_age_<map>_sd_report.txt / .csv.

  python3 06_build_inversion_sd.py --window 10000 16000 4096 4096
  python3 06_build_inversion_sd.py                 # biomass
  python3 06_build_inversion_sd.py --map biomass_q1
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
from lib.gami_q import sd  # noqa: E402


def main() -> None:
    p = parser(__doc__, rows=True)
    p.add_argument("--map", choices=products.INVERSIONS, default="biomass")
    a = p.parse_args()
    sd.build(load_config(a.config), window=window(a), rows=a.rows, key=a.map)


if __name__ == "__main__":
    main()
