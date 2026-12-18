#!/usr/bin/env python3
"""Build the prior-event raster of the EFDA pixels (sensitivity run ``prior_events`` of 05).

For each pixel with an EFDA year (latest agent year < reference_year, from
``00_materialize_year.py``), looks at the EFDA years before it (from ``agent_first_year``):

* band 1: number of earlier years with an EFDA event (any agent, any severity);
* band 2: largest dNBR × 1000 (pre − post, positive = loss) of those earlier events
  (nodata if none, or if none has a severity value).

Output ``rasters.prior_events`` (int16, 2 bands, nodata −32768 where the pixel has no EFDA
year). Used by ``process_efda_polygon`` when ``efda_prior_events`` is set: ``sr`` drops
pixels with an earlier stand-replacing event (band 2 ≥ efda_min_abs_dnbr × efda_dnbr_scale),
``any`` drops pixels with any earlier event (band 1 ≥ 1). Not needed by the central run.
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


def prior_events(year: np.ndarray, agent: np.ndarray, sev: np.ndarray, years: np.ndarray,
                 agent_nodata: int, min_valid: int, sev_nodata: int) -> tuple[np.ndarray, np.ndarray]:
    """Per pixel: (count, max dNBR) of the events in ``years`` strictly before ``year``.

    ``agent`` / ``sev``: (n_years, h, w) stacks for ``years``; ``year``: (h, w), YEAR_NODATA = none."""
    before = years[:, None, None] < year[None].astype(np.int32)
    event = before & (agent != agent_nodata) & (agent >= min_valid)
    n = event.sum(axis=0).astype(np.int16)
    s = np.where(event & (sev != sev_nodata), sev.astype(np.int32), NODATA)
    mx = s.max(axis=0).astype(np.int16)
    none = year == YEAR_NODATA
    n[none] = NODATA
    mx[none] = NODATA
    return n, mx


def build(cfg: dict, force: bool = False) -> Path:
    year_path = resolve_latest_year_path(cfg)
    agent_path = raster_path(cfg, "agent_multilayer")
    sev_path = raster_path(cfg, "severity_stack")
    out = raster_path(cfg, "prior_events")
    newest = max(p.stat().st_mtime for p in (year_path, agent_path, sev_path))
    if out.is_file() and not force and out.stat().st_mtime > newest:
        print(f"Up to date: {out}")
        return out
    opts = agent_stack_options(cfg)
    first, last = int(opts["first_year"]), int(opts["max_year"])
    tmp = out.with_suffix(".tmp.tif")
    counts = np.zeros(4, np.int64)  # pixels with a year; with ≥ 1 earlier event; with an earlier SR event; …
    thr = int(round(float(cfg.get("efda_min_abs_dnbr", 0.27)) * float(cfg.get("efda_dnbr_scale", 1000))))
    with rasterio.Env(GDAL_CACHEMAX=512), rasterio.open(year_path) as yr, \
            rasterio.open(agent_path) as ag, rasterio.open(sev_path) as sv:
        for src in (ag, sv):
            if (yr.transform, yr.shape, yr.crs) != (src.transform, src.shape, src.crs):
                raise ValueError(f"Grid mismatch between {year_path} and {src.name}")
        profile = {"driver": "GTiff", "height": yr.height, "width": yr.width, "count": 2,
                   "dtype": "int16", "crs": yr.crs, "transform": yr.transform, "nodata": NODATA,
                   "compress": "deflate", "predictor": 2, "tiled": True,
                   "blockxsize": 512, "blockysize": 512, "BIGTIFF": "IF_SAFER"}
        print(f"Prior EFDA events\n  {year_path}\n  {agent_path}\n  {sev_path}\n  → {out}", flush=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(tmp, "w", **profile) as dst:
            for _, w in dst.block_windows(1):
                year = yr.read(1, window=w)
                n = np.full(year.shape, NODATA, np.int16)
                mx = n.copy()
                has = year != YEAR_NODATA
                if has.any():
                    y_max = int(year[has].max())
                    years = np.arange(first, min(y_max, last))     # strictly before the latest year
                    if years.size:
                        bands = [int(y - first + 1) for y in years]
                        n, mx = prior_events(year, ag.read(bands, window=w), sv.read(bands, window=w),
                                             years, int(opts["nodata"]), int(opts["min_valid_value"]),
                                             int(sv.nodata))
                    else:
                        n[has] = 0
                    counts += [int(has.sum()), int((n[has] >= 1).sum()), int((mx[has] >= thr).sum()), 0]
                dst.write(np.stack([n, mx]), window=w)
    tmp.replace(out)
    print(f"Done: {counts[0]:,} EFDA pixels; {counts[1]:,} with an earlier event "
          f"({100 * counts[1] / max(counts[0], 1):.1f} %), {counts[2]:,} with an earlier dNBR ≥ {thr / 1000:g} "
          f"({100 * counts[2] / max(counts[0], 1):.1f} %)", flush=True)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    build(load_config(args.config), force=args.force)


if __name__ == "__main__":
    main()
