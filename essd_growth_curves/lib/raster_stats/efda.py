"""Build EFDA (disturbance-year) GRECO growth statistics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio

from lib.config import excluded_tfv_set
from lib.paths import greco_shapefile, output_dir, stats_path
from lib.raster_stats.agent_stack import (
    agent_stack_options,
    read_latest_year_window,
    resolve_latest_year_path,
)
from lib.raster_stats.common import (
    build_mask_raster_map,
    build_stat_raster_map,
    iter_row_strips,
    polygon_to_raster_with_bbox,
    read_greco_polygons,
    run_polygon_jobs,
    summarize_pixels,
)


def stand_replacing_mask(
    raster_paths: dict[str, str],
    window,
    year: np.ndarray,
    min_abs_dnbr: float,
    dnbr_scale: float = 10000.0,
) -> np.ndarray:
    """True where ``latest_year`` equals the EFDA ``year`` and dNBR ≥ min_abs_dnbr (``nbr``: NBR change
    × dnbr_scale, negative = loss; with 00b both describe the same EFDA event)."""
    with rasterio.open(raster_paths["latest_year"]) as src:
        latest = src.read(1, window=window, masked=True)
    with rasterio.open(raster_paths["nbr"]) as src:
        nbr = src.read(1, window=window, masked=True)
    # Integer comparisons only (a GRECO window holds ~10^8 pixels): dNBR (pre − post) >= thr  ⇔  nbr (post − pre) <= −thr·scale.
    limit = -int(round(float(min_abs_dnbr) * float(dnbr_scale)))
    keep = ~np.ma.getmaskarray(latest)
    keep &= ~np.ma.getmaskarray(nbr)
    keep &= np.ma.getdata(latest) == np.asarray(year)
    del latest
    keep &= np.ma.getdata(nbr) <= limit
    return keep


PRIOR_EVENT_MODES = ("sr", "any")


def prior_event_mask(path: str, window, mode: str, min_abs_dnbr: float | None, dnbr_scale: float) -> np.ndarray:
    """True where the pixel has an earlier EFDA event (00c raster): ``any`` = band 1 (count) ≥ 1;
    ``sr`` = band 2 (max dNBR × scale, positive = loss) ≥ min_abs_dnbr × scale."""
    with rasterio.open(path) as src:
        if mode == "any":
            n = src.read(1, window=window)
            return (n != src.nodata) & (n >= 1)
        if min_abs_dnbr is None:
            raise ValueError("efda_prior_events: sr needs efda_min_abs_dnbr")
        mx = src.read(2, window=window)
        return (mx != src.nodata) & (mx >= int(round(float(min_abs_dnbr) * float(dnbr_scale))))


def efda_severity_options(cfg: dict[str, Any]) -> dict[str, Any]:
    """Stand-replacing filter settings: efda_min_abs_dnbr (None = off), efda_dnbr_scale and
    efda_prior_events (None = off | sr | any, see ``prior_event_mask``)."""
    thr = cfg.get("efda_min_abs_dnbr")
    prior = cfg.get("efda_prior_events")
    if prior is not None and prior not in PRIOR_EVENT_MODES:
        raise ValueError(f"efda_prior_events must be null or one of {PRIOR_EVENT_MODES}, got {prior!r}")
    return {
        "min_abs_dnbr": None if thr is None else float(thr),
        "dnbr_scale": float(cfg.get("efda_dnbr_scale", 10000.0)),
        "prior_events": prior,
    }


def process_efda_polygon(
    raster_paths: dict[str, str],
    selected_stat_names: list[str],
    polygon,
    square_id: Any,
    excluded_tfv: list[str],
    agb_positive_only: bool = False,
    min_abs_dnbr: float | None = None,
    dnbr_scale: float = 10000.0,
    prior_events: str | None = None,
) -> pd.DataFrame:
    """Summarize AGB by disturbance year and TFV inside one GRECO polygon (read in row strips).

    ``min_abs_dnbr``: keep only stand-replacing events, i.e. pixels whose
    severity raster (``raster_paths['nbr']``, ΔNBR × ``dnbr_scale``, negative = loss) gives
    dNBR ≥ ``min_abs_dnbr``, kept only where ``raster_paths['latest_year']`` equals the
    EFDA year (with the EFDA v3.0 rasters from 00b both are the same event).
    ``prior_events`` (sr | any): also drop pixels with an earlier EFDA event (``prior_event_mask``).
    """
    polygon_raster, _, bbox_window = polygon_to_raster_with_bbox(polygon, raster_paths["TFV"])
    parts: dict[str, list[np.ndarray]] = {"tfv": [], "year": [], **{k: [] for k in selected_stat_names}}
    with rasterio.open(raster_paths["TFV"]) as src_tfv:
        srcs = {k: rasterio.open(raster_paths[k]) for k in selected_stat_names}
        try:
            for win, rows in iter_row_strips(bbox_window):
                tfv = src_tfv.read(1, window=win, masked=True)
                year = read_latest_year_window(raster_paths["year"], win)
                valid = ~np.ma.getmaskarray(year) & ~np.ma.getmaskarray(tfv) & (polygon_raster[rows] == 1)
                if min_abs_dnbr is not None and valid.any():
                    valid &= stand_replacing_mask(raster_paths, win, np.ma.filled(year, 0), min_abs_dnbr, dnbr_scale)
                if prior_events is not None and valid.any():
                    valid &= ~prior_event_mask(raster_paths["prior_events"], win, prior_events, min_abs_dnbr, dnbr_scale)
                if not valid.any():
                    continue
                values = {k: src.read(1, window=win, masked=True) for k, src in srcs.items()}
                if agb_positive_only:
                    # test option: drop pixels with AGB ≤ 0 (they are nodata in the age map)
                    for v in values.values():
                        valid &= np.ma.filled(v, 0) > 0
                # Raw values on valid pixels (a stat raster's own nodata is not masked here).
                for k, v in values.items():
                    parts[k].append(np.ma.getdata(v)[valid])
                parts["tfv"].append(np.ma.getdata(tfv)[valid])
                parts["year"].append(np.ma.getdata(year)[valid])
        finally:
            for src in srcs.values():
                src.close()
    if not parts["tfv"]:
        return pd.DataFrame()
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    return summarize_pixels(
        {k: cat[k] for k in selected_stat_names}, cat["year"], cat["tfv"],
        grid=square_id, excluded_tfv=excluded_tfv,
    )


def build_efda_stats(cfg: dict[str, Any], *, max_polygons: int | None = None) -> Path:
    """Write growth_stats_efda_greco.parquet (path from config)."""
    year_path = resolve_latest_year_path(cfg)
    mask_paths = build_mask_raster_map(cfg)
    mask_paths["year"] = year_path
    stat_paths = build_stat_raster_map(cfg)

    required = ["TFV", "year"]
    missing = [k for k in required if k not in mask_paths]
    if missing:
        raise KeyError(f"EFDA builder missing rasters: {missing}")
    if not stat_paths:
        raise KeyError("No AGB raster configured (rasters.agb).")

    raster_paths = {
        **{k: str(v) for k, v in mask_paths.items()},
        **{k: str(v) for k, v in stat_paths.items()},
    }
    opts = agent_stack_options(cfg)
    print(f"EFDA year source: {year_path} (ignore>={opts['max_year']})")
    sev = efda_severity_options(cfg)
    if sev["min_abs_dnbr"] is not None:
        from lib.paths import raster_path

        raster_paths["nbr"] = str(raster_path(cfg, "nbr_change"))
        raster_paths["latest_year"] = str(raster_path(cfg, "latest_year"))
        print(f"EFDA stand-replacing filter: dNBR >= {sev['min_abs_dnbr']} "
              f"(scale {sev['dnbr_scale']:g}; {raster_paths['nbr']})")
    if sev["prior_events"] is not None:
        from lib.paths import raster_path

        raster_paths["prior_events"] = str(raster_path(cfg, "prior_events"))
        print(f"EFDA prior-event filter: drop pixels with an earlier "
              f"{'stand-replacing' if sev['prior_events'] == 'sr' else 'EFDA'} event ({raster_paths['prior_events']})")

    with rasterio.open(raster_paths["TFV"]) as src:
        raster_crs = src.crs
    gdf = read_greco_polygons(greco_shapefile(cfg), raster_crs)
    if max_polygons is not None:
        gdf = gdf.iloc[: max(0, int(max_polygons))].copy()

    jobs = [
        {
            "raster_paths": raster_paths,
            "selected_stat_names": list(stat_paths.keys()),
            "polygon": row.geometry,
            "square_id": row["square_id"],
            "excluded_tfv": sorted(excluded_tfv_set(cfg)),
            "agb_positive_only": bool(cfg.get("agb_positive_only", False)),
            **sev,
        }
        for _, row in gdf.iterrows()
    ]

    out = stats_path(cfg, "efda")
    output_dir(cfg).mkdir(parents=True, exist_ok=True)
    run_polygon_jobs(
        worker=process_efda_polygon,
        jobs=jobs,
        workers=int(cfg.get("stats_workers", 4)),
        output_path=out,
        desc="build-efda",
    )
    return out
