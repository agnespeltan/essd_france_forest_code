"""Build GAMI-age GRECO growth statistics (EFDA-free pixels only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio

from lib.config import excluded_tfv_set
from lib.paths import greco_shapefile, output_dir, stats_path
from lib.raster_stats.agent_stack import (
    efda_free_mask_from_year,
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


def process_gami_polygon(
    raster_paths: dict[str, str],
    selected_stat_names: list[str],
    polygon,
    square_id: Any,
    excluded_tfv: list[str],
    agb_positive_only: bool = False,
) -> pd.DataFrame:
    """Summarize AGB by GAMI age and TFV (EFDA-free pixels only, read in row strips)."""
    polygon_raster, _, bbox_window = polygon_to_raster_with_bbox(polygon, raster_paths["TFV"])
    parts: dict[str, list[np.ndarray]] = {"tfv": [], "age": [], **{k: [] for k in selected_stat_names}}
    with rasterio.open(raster_paths["TFV"]) as src_tfv, rasterio.open(raster_paths["age_gami"]) as src_age:
        srcs = {k: rasterio.open(raster_paths[k]) for k in selected_stat_names}
        try:
            for win, rows in iter_row_strips(bbox_window):
                tfv = src_tfv.read(1, window=win, masked=True)
                age = src_age.read(1, window=win, masked=True)
                efda_free = efda_free_mask_from_year(raster_paths["year_efda"], win)
                valid = (
                    efda_free
                    & ~np.ma.getmaskarray(age)
                    & (np.ma.getdata(age) > 0)
                    & ~np.ma.getmaskarray(tfv)
                    & (polygon_raster[rows] == 1)
                )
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
                parts["age"].append(np.ma.getdata(age)[valid])
        finally:
            for src in srcs.values():
                src.close()
    if not parts["tfv"]:
        return pd.DataFrame()
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    return summarize_pixels(
        {k: cat[k] for k in selected_stat_names}, cat["age"], cat["tfv"],
        grid=square_id, excluded_tfv=excluded_tfv,
    )


def build_gami_stats(cfg: dict[str, Any], *, max_polygons: int | None = None) -> Path:
    """Write growth_stats_gami_greco.parquet (path from config)."""
    year_path = resolve_latest_year_path(cfg)
    mask_paths = build_mask_raster_map(cfg)
    mask_paths["year_efda"] = year_path
    stat_paths = build_stat_raster_map(cfg)

    required = ["TFV", "age_gami", "year_efda"]
    missing = [k for k in required if k not in mask_paths]
    if missing:
        raise KeyError(f"GAMI builder missing rasters: {missing}")
    if not stat_paths:
        raise KeyError("No AGB raster configured (rasters.agb).")

    raster_paths = {
        **{k: str(v) for k, v in mask_paths.items()},
        **{k: str(v) for k, v in stat_paths.items()},
    }
    print(f"GAMI EFDA-free mask from: {year_path}")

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
        }
        for _, row in gdf.iterrows()
    ]

    out = stats_path(cfg, "gami")
    output_dir(cfg).mkdir(parents=True, exist_ok=True)
    run_polygon_jobs(
        worker=process_gami_polygon,
        jobs=jobs,
        workers=int(cfg.get("stats_workers", 4)),
        output_path=out,
        desc="build-gami",
    )
    return out
