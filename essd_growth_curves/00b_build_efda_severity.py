#!/usr/bin/env python3
"""Build the ΔNBR raster of the EFDA event used by 01 (EFDA v3.0).

For each pixel, reads the severity band of the year in the latest-year raster from
``00_materialize_year.py`` (latest agent year < reference_year), so the severity
belongs to the same event as the age. Inputs: ``rasters.severity_stack`` (EFDA v3.0
disturbance severity, one band per year from ``agent_first_year``, dNBR = pre − post,
× 1000, warped to the TFV grid by ``00a_warp_efda_v30.sh``). Output:
``rasters.nbr_change`` as NBR change (post − pre) × 1000, negative = loss, int16,
nodata −32768 — the convention of ``stand_replacing_mask`` (``efda_dnbr_scale: 1000``).

Run after 00_materialize_year.py and before 01_build_efda.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import rasterio

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import load_config
from lib.paths import raster_path
from lib.raster_stats.agent_stack import YEAR_NODATA, agent_stack_options, resolve_latest_year_path

NODATA = -32768


def build(cfg: dict, force: bool = False) -> Path:
    year_path = resolve_latest_year_path(cfg)
    sev_path = raster_path(cfg, "severity_stack")
    out = raster_path(cfg, "nbr_change")
    if out.is_file() and not force and out.stat().st_mtime > max(year_path.stat().st_mtime, sev_path.stat().st_mtime):
        print(f"Up to date: {out}")
        return out
    first_year = int(agent_stack_options(cfg)["first_year"])
    tmp = out.with_suffix(".tmp.tif")
    n_event = n_sev = 0
    with rasterio.Env(GDAL_CACHEMAX=512), rasterio.open(year_path) as yr, rasterio.open(sev_path) as sv:
        if (yr.transform, yr.shape, yr.crs) != (sv.transform, sv.shape, sv.crs):
            raise ValueError(f"Grid mismatch between {year_path} and {sev_path}")
        profile = {"driver": "GTiff", "height": yr.height, "width": yr.width, "count": 1,
                   "dtype": "int16", "crs": yr.crs, "transform": yr.transform, "nodata": NODATA,
                   "compress": "deflate", "predictor": 2, "tiled": True,
                   "blockxsize": 512, "blockysize": 512, "BIGTIFF": "IF_SAFER"}
        print(f"Severity at the EFDA year\n  {year_path}\n  {sev_path}\n  → {out}", flush=True)
        with rasterio.open(tmp, "w", **profile) as dst:
            for _, w in dst.block_windows(1):
                year = yr.read(1, window=w).astype(np.int32)
                res = np.full(year.shape, NODATA, np.int16)
                has = year != YEAR_NODATA
                if has.any():
                    bands = np.unique(year[has]) - first_year + 1
                    stack = sv.read([int(b) for b in bands], window=w)
                    idx = np.searchsorted(bands, year[has] - first_year + 1)
                    r, c = np.nonzero(has)
                    v = stack[idx, r, c]
                    ok = v != sv.nodata
                    res[r[ok], c[ok]] = -v[ok]          # dNBR (pre − post) → NBR change (post − pre)
                    n_event += int(has.sum())
                    n_sev += int(ok.sum())
                dst.write(res, 1, window=w)
    tmp.replace(out)
    print(f"Done: {n_sev:,} / {n_event:,} event pixels with a severity value", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    build(load_config(args.config), force=args.force)


if __name__ == "__main__":
    main()
