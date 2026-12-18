#!/usr/bin/env python3
"""Published map stand (stand age) and sensitivity maps stand_gami, species_corrected_gami, in one pass over the forest pixels.

stand_gami   GAMI v3.1 native cell age (~100 m) on the 30 m grid (cell holding the pixel centre, no resampling);
     GAMI gaps filled by AGB-matched donors (same TFV group / TFV and AGB class, nearest level with enough donors)
stand  stand_gami with the known age 2020 − event year on stand-replacing EFDA v3.0 pixels               (published)
species_corrected_gami   stand_gami + Δ_G(TFV), clipped at 0 (GAMI on the growth curves' age axis)                         (sensitivity)
Each with a std raster. Details: lib/gami_a/build.py, lib/gami_a/fill.py; file names: lib/products.py.

Outputs: Age_map_stand/ forest_age_stand_30m.tif, _sd_30m.tif, _flags_30m.tif, known_age_30m.tif, report,
fill test; Age_map_sensitivity/gami/ forest_age_stand_gami/species_corrected_gami_30m.tif, their _sd, forest_age_gami_flags_30m.tif
[forest_age_stand_gami_nn_30m.tif with --with-nn].

  python3 02_build_stand_age.py --window 10000 16000 4096 4096
  python3 02_build_stand_age.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cli import parser, window  # noqa: E402
from lib.config import load_config  # noqa: E402
from lib.gami_a import build  # noqa: E402


def main() -> None:
    p = parser(__doc__)
    p.add_argument("--with-nn", action="store_true", help="also write the nearest-donor-cell fill (sensitivity)")
    p.add_argument("--fill-edges", action="store_true",
                   help="fill GAMI edge cells (next to a GAMI hole) from donors instead of keeping their GAMI age")
    p.add_argument("--fill-mixed", action="store_true",
                   help="fill mixed GAMI cells (forest share < gami_a.mixed_max_f, flag 128) from donors (sensitivity)")
    a = p.parse_args()
    build.build(load_config(a.config), window=window(a), with_nn=a.with_nn, fill_edges=a.fill_edges,
                fill_mixed=a.fill_mixed)


if __name__ == "__main__":
    main()
