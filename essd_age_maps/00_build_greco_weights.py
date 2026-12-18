#!/usr/bin/env python3
"""GRECO soft-edge weight rasters (signed distance to the GRECO borders → tanh weights in [0, 1000]).

  python3 00_build_greco_weights.py [--force]
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cli import parser  # noqa: E402
from lib.config import load_config  # noqa: E402
from lib.weights.distance_masks import build_greco_weights  # noqa: E402


def main() -> None:
    p = parser(__doc__, window=False)
    p.add_argument("--force", action="store_true", help="rebuild existing weights")
    a = p.parse_args()
    cfg = load_config(a.config)
    print(f"Done: {build_greco_weights(cfg, force=a.force or bool(cfg.get('force')))}")


if __name__ == "__main__":
    main()
