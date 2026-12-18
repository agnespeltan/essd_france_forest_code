#!/usr/bin/env python3
"""Run the whole disturbance chain, in order.

  00 materialize → 01 patches → 01b forest area → 02 trends → 03 AGB stats →
  04 severity → [05 trend sensitivity → 06 severity sensitivity] → 07 η² → 08 figures

05–06 run only with ``--with-sensitivity``; then 01 also builds the majority and ΔNBR
patch variants in the same pass. 03 and 06 share one per-pixel AGB cache
(``sens_pixel_cache``), rebuilt automatically when an input raster changes.
07 uses the mean harvest age CSV from ``essd_harvest_age`` if it is present in
output_dir; that project needs 00–04, so for the published η² run ``--stop-after 04``,
then essd_harvest_age, then this script with ``--skip-build --start-at 07``.

Example::

  python3 run_all.py --workers 8
  python3 run_all.py --skip-build                 # 02, 04, 07, 08 on existing builds
  python3 run_all.py --start-at 07                # η² + figures only
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import load_config
from lib.raster.agent_stack import materialize_from_config
from lib.raster.agb_cache import build_agb_stats_cached
from lib.raster.forest_area import build_forest_area
from lib.raster.patches import ALL_PATCH_VARIANTS, build_patches
from lib.severity.pipeline import compute_severity
from lib.trends.pipeline import fit_trends

STEPS = ("00", "01", "01b", "02", "03", "04", "05", "06", "07", "08")
BUILD_STEPS = {"00", "01", "01b", "03"}  # skipped by --skip-build
SENSITIVITY_STEPS = {"05", "06"}  # only with --with-sensitivity


def _script(name: str):
    """Import a numbered script (file names start with a digit) to call its run()."""
    path = ROOT / name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--max-polygons", type=int, default=None, help="Smoke test: first N SER polygons")
    p.add_argument("--skip-build", action="store_true",
                   help="Skip 00, 01, 01b, 03; use existing rasters/parquets")
    p.add_argument("--with-sensitivity", action="store_true", help="Also run 05 and 06")
    p.add_argument("--force-year", action="store_true", help="Rebuild latest/previous-year GeoTIFFs")
    p.add_argument("--start-at", choices=STEPS, default="00")
    p.add_argument("--stop-after", choices=STEPS, default="08")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.workers is not None:
        cfg["workers"] = args.workers

    lo, hi = STEPS.index(args.start_at), STEPS.index(args.stop_after)
    todo = [
        s for s in STEPS[lo : hi + 1]
        if not (args.skip_build and s in BUILD_STEPS)
        and not (s in SENSITIVITY_STEPS and not args.with_sensitivity)
    ]
    print("Steps:", " → ".join(todo))

    for step in todo:
        print(f"=== {step} ===", flush=True)
        if step == "00":
            for path in materialize_from_config(cfg, force=args.force_year):
                print(path)
        elif step == "01":
            variants = ALL_PATCH_VARIANTS if args.with_sensitivity else None
            print(build_patches(cfg, max_polygons=args.max_polygons, variants=variants))
        elif step == "01b":
            print(build_forest_area(cfg))
        elif step == "02":
            print(fit_trends(cfg))
        elif step == "03":
            print(build_agb_stats_cached(cfg, max_polygons=args.max_polygons))
        elif step == "04":
            print(compute_severity(cfg))
        elif step == "05":
            _script("05_trend_sensitivity.py").run(cfg)
        elif step == "06":
            _script("06_severity_sensitivity.py").run(cfg, max_polygons=args.max_polygons)
        elif step == "07":
            out = Path(cfg["output_dir"]).expanduser()
            if not any((out / n).is_file() for n in (
                "disturbance_trends_with_harvest_age.csv", "disturbance_trends_with_rotation.csv")):
                print("  note: no harvest-age CSV in output_dir; run essd_harvest_age after 04 "
                      "to include mean harvest age in η²")
            _script("07_compute_variance.py").run(cfg)
        elif step == "08":
            _script("08_make_figures.py").run(cfg, config_name=str(args.config))


if __name__ == "__main__":
    main()
