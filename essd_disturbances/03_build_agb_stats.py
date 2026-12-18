#!/usr/bin/env python3
"""Build AGB quantile stats for before/after disturbance year windows."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import load_config
from lib.raster.agb_cache import build_agb_stats_cached
from lib.raster.agb_stats import build_agb_stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--max-polygons", type=int, default=None, help="Smoke test: first N SER polygons")
    p.add_argument("--no-cache", action="store_true",
                   help="Read the rasters directly (no shared pixel cache with 06)")
    p.add_argument("--rebuild-cache", action="store_true", help="Rewrite the pixel cache first")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.workers is not None:
        cfg["workers"] = args.workers
    if args.no_cache:
        path = build_agb_stats(cfg, max_polygons=args.max_polygons)
    else:
        path = build_agb_stats_cached(cfg, max_polygons=args.max_polygons,
                                      rebuild_cache=args.rebuild_cache)
    print(f"Done: {path}")


if __name__ == "__main__":
    main()
