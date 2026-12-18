#!/usr/bin/env python3
"""q of the published biomass map: median pixel ratio AGB / S50(A_c + Δ_G) per ~1 km block of reference GAMI cells
(fallback ~5 km block, then national), ln q bilinear between block centres. Needs step 03.
Details: lib/gami_q/blocks.py.

Output: Age_map_biomass/gami_q_blocks.tif (native grid, band 1 = q), gami_q_blocks_report.txt.

  python3 04_build_q_blocks.py --window 10000 16000 4096 4096
  python3 04_build_q_blocks.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cli import parser, window  # noqa: E402
from lib.config import load_config  # noqa: E402
from lib.gami_q import blocks  # noqa: E402


def main() -> None:
    a = parser(__doc__).parse_args()
    blocks.build(load_config(a.config), window=window(a))


if __name__ == "__main__":
    main()
