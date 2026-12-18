"""Shared polygon / percentile helpers for EFDA and GAMI builders."""

from __future__ import annotations

import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds

# Config raster key → column prefix in stats parquets.
# Short names are historical (French "biomasse"); meaning is documented in the README.
STAT_COLUMN_NAMES = {
    "agb": "biomasseM",  # AGB (Mg/ha); column prefix kept for parquet schema
}

DEFAULT_STAT_KEYS = tuple(STAT_COLUMN_NAMES.keys())


def normalize_tfv_label(tfv: Any) -> str:
    """Canonical string label for a TFV code or aggregate name."""
    if tfv is None or (isinstance(tfv, float) and not np.isfinite(tfv)):
        return "nan"
    if isinstance(tfv, str):
        if tfv == "forest":
            return "forest"
        try:
            return str(int(float(tfv)))
        except ValueError:
            return tfv
    if isinstance(tfv, (float, np.floating, int, np.integer)):
        return str(int(tfv))
    return str(tfv)


def is_excluded_tfv(tfv: Any, excluded: Iterable[str]) -> bool:
    return normalize_tfv_label(tfv) in {str(x) for x in excluded}


QUANTILES = tuple(range(5, 100, 5))


def summarize_pixels(
    data_dict: dict[str, np.ndarray],
    age_values: np.ndarray,
    tfv_values: np.ndarray,
    *,
    grid: Any,
    excluded_tfv: Iterable[str] = (),
) -> pd.DataFrame:
    """Per TFV × age: count / min / max / sum and percentiles 5…95 of each variable.

    Rows by TFV, then age; column ``year`` holds the age key (calendar disturbance year for
    EFDA, GAMI age for GAMI), ``grid`` the GRECO id. One sort over 1-D pixel arrays;
    percentiles use numpy's linear rule; NaNs are left out of every statistic.
    """
    tfv_values = np.asarray(tfv_values)
    age_values = np.asarray(age_values)
    codes = np.unique(tfv_values)
    keep_codes = [c for c in codes if not is_excluded_tfv(c, excluded_tfv)]
    if len(keep_codes) < len(codes):
        sel = np.isin(tfv_values, keep_codes)
        tfv_values, age_values = tfv_values[sel], age_values[sel]
        data_dict = {k: np.asarray(v)[sel] for k, v in data_dict.items()}
    if tfv_values.size == 0:
        return pd.DataFrame()

    order = np.lexsort((age_values, tfv_values))
    t_sorted, a_sorted = tfv_values[order], age_values[order]
    new = np.ones(t_sorted.size, dtype=bool)
    new[1:] = (t_sorted[1:] != t_sorted[:-1]) | (a_sorted[1:] != a_sorted[:-1])
    starts = np.flatnonzero(new)
    sizes = np.diff(np.append(starts, t_sorted.size))
    group_id = np.repeat(np.arange(starts.size), sizes)

    out: dict[str, Any] = {"year": a_sorted[starts]}
    pct: dict[str, np.ndarray] = {}
    for key, values in data_dict.items():
        values = np.asarray(values)
        # Sort values inside each group; NaNs go last within their group.
        v = values[np.lexsort((values, age_values, tfv_values))]
        finite = ~np.isnan(v) if v.dtype.kind == "f" else np.ones(v.size, dtype=bool)
        n = np.bincount(group_id, weights=finite, minlength=starts.size).astype(np.int64)
        has = n > 0
        first = v[starts]
        last = v[starts + np.maximum(n - 1, 0)]
        nan = np.array(np.nan, dtype=v.dtype) if v.dtype.kind == "f" else np.nan
        out[f"{key}_count"] = n
        out[f"{key}_min"] = np.where(has, first, nan)
        out[f"{key}_max"] = np.where(has, last, nan)
        out[f"{key}_sum"] = np.bincount(
            group_id, weights=np.where(finite, v, 0).astype(np.float64), minlength=starts.size
        ).astype(v.dtype if v.dtype.kind == "f" else np.float64)
        q = np.asarray(QUANTILES, dtype=np.float64)[None, :] / 100.0
        pos = q * np.maximum(n - 1, 0)[:, None]
        lo = np.floor(pos).astype(np.int64)
        hi = np.minimum(lo + 1, np.maximum(n - 1, 0)[:, None])
        frac = pos - lo
        v_lo = v[starts[:, None] + lo].astype(np.float64)
        v_hi = v[starts[:, None] + hi].astype(np.float64)
        p = v_lo + (v_hi - v_lo) * frac
        p[~has] = np.nan
        pct[key] = p
    for j, q in enumerate(QUANTILES):
        for key in data_dict:
            out[f"{key}_{q}th"] = pct[key][:, j]

    summary = pd.DataFrame(out)
    summary["grid"] = grid
    summary["TFV"] = [normalize_tfv_label(t) for t in t_sorted[starts]]
    return summary


def iter_row_strips(bbox_window, rows: int = 2048):
    """Integer sub-windows of ``bbox_window`` (full width, ``rows`` rows each) and their row slices."""
    col_off, row_off = int(round(bbox_window.col_off)), int(round(bbox_window.row_off))
    width, height = int(round(bbox_window.width)), int(round(bbox_window.height))
    for r0 in range(0, height, rows):
        h = min(rows, height - r0)
        yield Window(col_off, row_off + r0, width, h), slice(r0, r0 + h)


def polygon_to_raster_with_bbox(polygon, reference_raster_path: str | Path):
    """Rasterize a polygon within a grid-aligned bbox of the reference raster."""
    with rasterio.open(reference_raster_path) as ref_raster:
        transform = ref_raster.transform
        resolution = (transform.a, -transform.e)
        raster_bounds = ref_raster.bounds
        polygon_bounds = polygon.bounds

        def snap_to_grid(value, res, offset, snap_function):
            snapped_value = snap_function((value - offset) / res) * res + offset
            return np.round(snapped_value / res) * res

        aligned_bounds = (
            max(raster_bounds.left, snap_to_grid(polygon_bounds[0], resolution[0], transform.c, np.floor)),
            max(raster_bounds.bottom, snap_to_grid(polygon_bounds[1], resolution[1], transform.f, np.floor)),
            min(raster_bounds.right, snap_to_grid(polygon_bounds[2], resolution[0], transform.c, np.ceil)),
            min(raster_bounds.top, snap_to_grid(polygon_bounds[3], resolution[1], transform.f, np.ceil)),
        )
        if aligned_bounds[0] >= aligned_bounds[2] or aligned_bounds[1] >= aligned_bounds[3]:
            raise ValueError("Aligned bounds result in an invalid or empty bounding box.")

        bbox_window = from_bounds(*aligned_bounds, transform=transform)
        height = int(np.round((aligned_bounds[3] - aligned_bounds[1]) / resolution[1]))
        width = int(np.round((aligned_bounds[2] - aligned_bounds[0]) / resolution[0]))
        bbox_transform = rasterio.windows.transform(bbox_window, transform)
        polygon_raster = rasterize(
            [(polygon, 1)],
            out_shape=(height, width),
            transform=bbox_transform,
            fill=0,
            dtype="uint8",
            all_touched=False,
        )
    return polygon_raster, bbox_transform, bbox_window


def read_greco_polygons(shapefile_path: str | Path, raster_crs) -> gpd.GeoDataFrame:
    """Load GRECO polygons and dissolve by region id (column ``square_id``)."""
    gdf = gpd.read_file(shapefile_path)
    if "ser_num" in gdf.columns:
        gdf = gdf.rename(columns={"ser_num": "square_id"})
    elif "GRECO" in gdf.columns:
        gdf = gdf.rename(columns={"GRECO": "square_id"})
    elif "square_id" not in gdf.columns:
        raise ValueError(
            f"Shapefile must contain GRECO, ser_num, or square_id columns: {shapefile_path}"
        )
    # Internal name square_id; written to parquet as column ``grid`` (= GRECO id).
    gdf = gdf.dissolve(by="square_id").reset_index()
    return gdf.to_crs(raster_crs)


def build_stat_raster_map(cfg: dict[str, Any]) -> dict[str, Path]:
    """
    Map legacy stats column names → absolute raster paths.

    Uses config keys under rasters.* (e.g. agb → biomasseM column prefix).
    """
    from lib.paths import raster_path

    out: dict[str, Path] = {}
    for config_key, column_name in STAT_COLUMN_NAMES.items():
        try:
            path = raster_path(cfg, config_key)
        except KeyError:
            continue
        if not path.is_file():
            print(f"Note: skipping missing raster rasters.{config_key}: {path}")
            continue
        out[column_name] = path
    return out


def build_mask_raster_map(cfg: dict[str, Any]) -> dict[str, Path]:
    """Supporting rasters needed for masks / IDs (legacy keys)."""
    from lib.paths import raster_path

    mapping = {
        "TFV": "tfv",
        "age_gami": "gami_age_mean",
    }
    out: dict[str, Path] = {}
    for key, config_key in mapping.items():
        try:
            out[key] = raster_path(cfg, config_key)
        except KeyError:
            continue
    # Year map comes from 00_materialize_year (resolve_latest_year_path), not here.
    return out


def run_polygon_jobs(
    *,
    worker: Callable[..., pd.DataFrame],
    jobs: list[dict[str, Any]],
    workers: int,
    output_path: Path,
    desc: str,
) -> pd.DataFrame:
    """Run per-polygon workers and write one parquet (GRECO-scale: small N)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        output_path.unlink()

    frames: list[pd.DataFrame] = []
    total = len(jobs)
    print(f"{desc}: {total} polygons, workers={workers}")

    if total == 0:
        empty = pd.DataFrame()
        empty.to_parquet(output_path, index=False)
        return empty

    if workers <= 1 or total == 1:
        for i, job in enumerate(jobs, start=1):
            df = worker(**job)
            if df is not None and not df.empty:
                frames.append(df)
            print(f"{desc}: {i}/{total}")
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(worker, **job): idx for idx, job in enumerate(jobs)}
            done = 0
            for future in as_completed(futures):
                df = future.result()
                if df is not None and not df.empty:
                    frames.append(df)
                done += 1
                print(f"{desc}: {done}/{total}")

    if not frames:
        result = pd.DataFrame()
    else:
        result = pd.concat(frames, ignore_index=True)
        result["TFV"] = result["TFV"].astype(str)

    result.to_parquet(output_path, index=False)
    print(f"{desc}: wrote {len(result)} rows → {output_path}")
    del frames
    gc.collect()
    return result
