#!/usr/bin/env python3
"""Run 00 → 04 in order: latest disturbance year → EFDA event ΔNBR (00b) → EFDA stats → GAMI stats → Δ_G → fit.
Then run 05_sensitivity, 06_bootstrap, 07_variance, 08_figures as needed."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import load_config
from lib.fit.pipeline import fit_growth_curves
from lib.raster_stats.agent_stack import materialize_from_config
from lib.raster_stats.efda import build_efda_stats
from lib.raster_stats.gami import build_gami_stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=ROOT / "config.yaml",
        help="YAML config (default: ./config.yaml)",
    )
    p.add_argument("--workers", type=int, default=None, help="fit workers (04); 01–02 use stats_workers")
    p.add_argument("--max-polygons", type=int, default=None, help="Smoke test: first N GRECO polygons")
    p.add_argument("--force-year", action="store_true", help="Rebuild latest-year GeoTIFF")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.workers is not None:
        cfg["workers"] = args.workers

    print("=== 00 materialize year ===")
    print(materialize_from_config(cfg, force=args.force_year))
    print("=== 00b EFDA event severity ===")
    subprocess.run([sys.executable, str(ROOT / "00b_build_efda_severity.py"), "--config", str(args.config)]
                   + (["--force"] if args.force_year else []), check=True)
    print("=== 01 build EFDA ===")
    print(build_efda_stats(cfg, max_polygons=args.max_polygons))
    print("=== 02 build GAMI ===")
    print(build_gami_stats(cfg, max_polygons=args.max_polygons))
    print("=== 03 delta_G ===")
    subprocess.run([sys.executable, str(ROOT / "03_delta_g.py"), "--config", str(args.config)], check=True)
    print("=== 04 fit curves ===")
    for target, path in fit_growth_curves(cfg).items():
        print(f"{target}: {path}")


if __name__ == "__main__":
    main()
