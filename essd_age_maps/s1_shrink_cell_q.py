#!/usr/bin/env python3
"""Sensitivity map biomass_qcell: one shrunk q per GAMI cell instead of the 1 km blocks of biomass.

ln q = w ln q_raw + (1 − w) m; m = median ln q_raw of reference cells (interior, ≥ 40 yr) within ~1 km (then ~5 km,
SER, GRECO, national); w = τ²/s² per 10-yr GAMI age class. Needs step 03. Details: lib/gami_q/shrink.py.

Output: Age_map_sensitivity/biomass_qcell/gami_q_shrunk.tif (bands q, w, q_local, sd_lnq, level), gami_q_shrunk_report.txt/.csv,
gami_q_shrunk_classes.csv, gami_native_regions.npz (cache). Then steps 05 and 06 with --map biomass_qcell.

  python3 s1_shrink_cell_q.py --window 10000 16000 4096 4096
  python3 s1_shrink_cell_q.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cli import parser, window  # noqa: E402
from lib.config import load_config  # noqa: E402
from lib.gami_q import shrink  # noqa: E402


def main() -> None:
    a = parser(__doc__).parse_args()
    shrink.build(load_config(a.config), window=window(a))


if __name__ == "__main__":
    main()
