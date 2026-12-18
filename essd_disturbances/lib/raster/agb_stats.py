"""Build AGB quantile stats by disturbance year-window from latest year+agent maps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio

from lib.config import output_path
from lib.raster.agent_stack import (
    AGENT_NODATA,
    stand_replacing,
    YEAR_NODATA,
    resolve_latest_agent_path,
    resolve_latest_dnbr_path,
    resolve_latest_year_path,
    resolve_previous_year_path,
)
from lib.raster.geometry import (
    parse_inclusive_year_range,
    polygon_to_raster_with_bbox,
    read_ser_polygons,
)
from lib.raster.jobs import run_polygon_jobs
from lib.raster.patches import _FOREST_TFV, _FOREST_TFV_ARR


def tile_ids(transform, shape: tuple[int, int], tile_m: float) -> np.ndarray:
    """Square-tile id (int64) of every pixel centre in a window (projected CRS, metres)."""
    h, w = shape
    xs = transform.c + (np.arange(w) + 0.5) * transform.a
    ys = transform.f + (np.arange(h) + 0.5) * transform.e
    tx = np.floor(xs / tile_m).astype(np.int64)
    ty = np.floor(ys / tile_m).astype(np.int64)
    return ty[:, None] * 1_000_000 + tx[None, :]


def _weighted_quantiles(sorted_vals: np.ndarray, w: np.ndarray, qs: tuple[float, ...]) -> list[float]:
    """Quantiles of ``sorted_vals`` with integer weights ``w`` (same order)."""
    cw = np.cumsum(w)
    total = cw[-1]
    out = []
    for q in qs:
        i = int(np.searchsorted(cw, q * total, side="left"))
        out.append(float(sorted_vals[min(i, len(sorted_vals) - 1)]))
    return out


def block_bootstrap_se(
    values: np.ndarray,
    tiles: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator,
    max_pixels: int = 200_000,
) -> dict[str, float]:
    """Spatial block bootstrap: resample tiles with replacement.

    Returns the SE of the median (``boot_se_q50``), of ½(q05 + q50) (``boot_se_mid``), of the
    mean (``boot_se_mean``), of ½(q05 + mean) (``boot_se_mid_mean``), and the number of tiles. Large groups are subsampled to ``max_pixels`` pixels (uniform, so tile
    shares are kept) before resampling; the SE is dominated by between-tile variation.
    """
    ok = np.isfinite(values)
    values, tiles = values[ok], tiles[ok]
    _, tile_idx = np.unique(tiles, return_inverse=True)
    n_tiles = int(tile_idx.max()) + 1 if tile_idx.size else 0
    out = {"boot_se_q50": np.nan, "boot_se_mid": np.nan, "boot_se_mean": np.nan,
           "boot_se_mid_mean": np.nan, "n_tiles": n_tiles}
    if n_tiles < 2 or n_boot < 2:
        return out
    if values.size > max_pixels:
        keep = rng.choice(values.size, size=max_pixels, replace=False)
        values, tile_idx = values[keep], tile_idx[keep]
    order = np.argsort(values, kind="stable")
    v_sorted = values[order]
    t_sorted = tile_idx[order]
    q50s = np.empty(n_boot)
    mids = np.empty(n_boot)
    means = np.empty(n_boot)
    mid_means = np.empty(n_boot)
    for b in range(n_boot):
        counts = np.bincount(rng.integers(0, n_tiles, n_tiles), minlength=n_tiles)
        w = counts[t_sorted]
        if w.sum() == 0:
            q50s[b] = mids[b] = means[b] = mid_means[b] = np.nan
            continue
        q05, q50 = _weighted_quantiles(v_sorted, w, (0.05, 0.50))
        mean = float(np.dot(w, v_sorted) / w.sum())
        q50s[b] = q50
        mids[b] = 0.5 * (q05 + q50)
        means[b] = mean
        mid_means[b] = 0.5 * (q05 + mean)
    out["boot_se_q50"] = float(np.nanstd(q50s, ddof=1))
    out["boot_se_mid"] = float(np.nanstd(mids, ddof=1))
    out["boot_se_mean"] = float(np.nanstd(means, ddof=1))
    out["boot_se_mid_mean"] = float(np.nanstd(mid_means, ddof=1))
    return out


def _quantile_summary(
    values: np.ndarray,
    tiles: np.ndarray | None = None,
    *,
    n_boot: int = 0,
    rng: np.random.Generator | None = None,
    max_pixels: int = 200_000,
) -> dict[str, float]:
    stats = _plain_quantile_summary(values)
    if tiles is not None and n_boot > 0 and stats["count"] > 0:
        stats.update(
            block_bootstrap_se(values, tiles, n_boot=n_boot, rng=rng, max_pixels=max_pixels)
        )
    return stats


def check_same_grid(path: str, ref_path: str) -> None:
    """Raise if ``path`` is not on the grid (CRS, transform, shape) of ``ref_path``."""
    with rasterio.open(path) as a, rasterio.open(ref_path) as b:
        same = a.crs == b.crs and a.transform.almost_equals(b.transform) and a.shape == b.shape
    if not same:
        raise ValueError(f"{path} is not on the grid of {ref_path}")


def _plain_quantile_summary(values: np.ndarray) -> dict[str, float]:
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {
            "count": 0,
            "mean": np.nan,
            "std": np.nan,
            "q05": np.nan,
            "q25": np.nan,
            "q50": np.nan,
            "q75": np.nan,
            "q95": np.nan,
        }
    return {
        "count": int(values.size),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
        "q05": float(np.quantile(values, 0.05)),
        "q25": float(np.quantile(values, 0.25)),
        "q50": float(np.quantile(values, 0.50)),
        "q75": float(np.quantile(values, 0.75)),
        "q95": float(np.quantile(values, 0.95)),
    }


def _process_ser_agb(
    *,
    tfv_path: str,
    agb_path: str,
    latest_year_path: str,
    latest_agent_path: str,
    windows: list[tuple[str, np.ndarray]],
    before_range: str,
    polygon,
    square_id,
    include_forest: bool,
    tile_m: float = 10_000.0,
    n_boot: int = 0,
    max_boot_pixels: int = 200_000,
    seed: int = 0,
    previous_year_path: str | None = None,
    before_clean_years: int = 0,
    previous_min_gap: int = 2,
    dnbr_path: str | None = None,
    min_dnbr: float | None = None,
) -> pd.DataFrame:
    polygon_raster, bbox_transform, bbox_window = polygon_to_raster_with_bbox(polygon, tfv_path)
    rng = np.random.default_rng([int(seed), int(square_id)])
    tiles_all = tile_ids(bbox_transform, polygon_raster.shape, tile_m) if n_boot > 0 else None

    with rasterio.open(tfv_path) as tfv_src:
        tfv = tfv_src.read(1, window=bbox_window)
        base_mask = (tfv != tfv_src.nodata) & (polygon_raster == 1)
        tfv_on = tfv[base_mask].astype(np.int64, copy=False)
        if tfv_on.size:
            tfv_bincount = np.bincount(tfv_on)
        else:
            tfv_bincount = np.zeros(1, dtype=np.int64)
        forest_pixel_count = int(np.isin(tfv_on, _FOREST_TFV_ARR).sum())

    with rasterio.open(agb_path) as agb_src:
        agb = agb_src.read(1, window=bbox_window).astype(float)
        agb_nodata = agb_src.nodata
        if agb_nodata is not None:
            agb = np.where(agb == agb_nodata, np.nan, agb)

    with rasterio.open(latest_year_path) as ly_src:
        latest = ly_src.read(1, window=bbox_window).astype(np.int32)
        ly_nodata = ly_src.nodata if ly_src.nodata is not None else YEAR_NODATA
        latest = np.where(latest == ly_nodata, -1, latest)

    with rasterio.open(latest_agent_path) as la_src:
        agent = la_src.read(1, window=bbox_window)
        la_nodata = la_src.nodata if la_src.nodata is not None else AGENT_NODATA

    previous = None
    if before_clean_years > 0:
        with rasterio.open(previous_year_path) as pv_src:
            previous = pv_src.read(1, window=bbox_window).astype(np.int32)
            pv_nodata = pv_src.nodata if pv_src.nodata is not None else YEAR_NODATA
            previous = np.where(previous == pv_nodata, -1, previous)

    # ΔNBR of each pixel's latest event (from 00; × DNBR_SCALE, positive = loss). Both
    # windows are filtered, so before and after cohorts hold the same kind of event.
    dnbr = None
    if min_dnbr is not None:
        with rasterio.open(dnbr_path) as dn_src:
            dnbr = dn_src.read(1, window=bbox_window)

    results: list[pd.DataFrame] = []
    for label, years in windows:
        year_set = set(int(y) for y in years)
        mask_valid = (
            base_mask
            & (agent != la_nodata)
            & np.isin(agent, [1, 2, 3])
            & np.isin(latest, list(year_set))
            & np.isfinite(agb)
        )
        # Before cohort = pre-disturbance reference: drop AGB == 0 pixels
        is_before = label == before_range
        if is_before:
            mask_valid = mask_valid & (agb > 0)
        if not np.any(mask_valid):
            continue
        # Before cohort: a pixel also disturbed within ``before_clean_years`` before the window
        # start has not regrown, so its AGB is not a pre-disturbance reference (dropped below).
        # The previous year counts only if it is >= ``previous_min_gap`` years before the
        # latest one: consecutive-year detections are usually one event.
        prev_recent = np.zeros(int(mask_valid.sum()), dtype=bool)
        if is_before and previous is not None:
            cutoff = int(min(years)) - int(before_clean_years)
            pv = previous[mask_valid]
            prev_recent = (pv >= cutoff) & (latest[mask_valid] - pv >= int(previous_min_gap))

        # ΔNBR sensitivity: keep stand-replacing events only (ΔNBR >= thr), both windows.
        dnbr_drop = np.zeros_like(prev_recent)
        if dnbr is not None:
            dnbr_drop = ~stand_replacing(dnbr[mask_valid], min_dnbr)

        tfv_v = tfv[mask_valid]
        agent_v = agent[mask_valid].astype(np.int64, copy=False)
        # 1+2 → unplanned, 3 → harvest
        agent_class = np.where(agent_v == 3, "harvest", "unplanned")
        agb_v = agb[mask_valid]

        data = pd.DataFrame(
            {
                "TFV": tfv_v,
                "agent_class": agent_class,
                "agb": agb_v,
                "tile": tiles_all[mask_valid] if tiles_all is not None else 0,
                "prev_recent": prev_recent,
                "dnbr_drop": dnbr_drop,
            }
        )

        def _summary(g: pd.DataFrame) -> dict[str, float]:
            prev = g["prev_recent"].to_numpy()
            low = g["dnbr_drop"].to_numpy()
            keep = ~prev & ~low
            stats = _quantile_summary(
                g["agb"].to_numpy(dtype=float)[keep],
                g["tile"].to_numpy()[keep] if tiles_all is not None else None,
                n_boot=n_boot,
                rng=rng,
                max_pixels=max_boot_pixels,
            )
            stats["n_dropped_prev"] = int(prev.sum())
            stats["n_dropped_dnbr"] = int((low & ~prev).sum())
            return stats

        rows = []
        for (tfv_val, ac), g in data.groupby(["TFV", "agent_class"], sort=False):
            stats = _summary(g)
            tfv_i = int(tfv_val)
            vpc = int(tfv_bincount[tfv_i]) if 0 <= tfv_i < len(tfv_bincount) else 0
            stats.update(
                {
                    "TFV": tfv_val,
                    "agent_class": ac,
                    "year_range": label,
                    "grid": square_id,
                    "valid_pixel_count": vpc,
                }
            )
            rows.append(stats)
        if rows:
            results.append(pd.DataFrame(rows))

        if include_forest:
            forest = data.loc[data["TFV"].isin(list(_FOREST_TFV))]
            if not forest.empty:
                f_rows = []
                for ac, g in forest.groupby("agent_class", sort=False):
                    stats = _summary(g)
                    stats.update(
                        {
                            "TFV": "Forest",
                            "agent_class": ac,
                            "year_range": label,
                            "grid": square_id,
                            "valid_pixel_count": forest_pixel_count,
                        }
                    )
                    f_rows.append(stats)
                results.append(pd.DataFrame(f_rows))

    if not results:
        return pd.DataFrame()
    out = pd.concat(results, ignore_index=True)
    out["TFV"] = out["TFV"].astype(str)
    return out


def build_agb_stats(cfg: dict[str, Any], *, max_polygons: int | None = None) -> Path:
    """Build AGB year-range stats parquet (before/after windows)."""
    rasters = cfg["rasters"]
    tfv_path = str(Path(rasters["tfv"]).expanduser())
    agb_path = str(Path(rasters["agb"]).expanduser())
    ser_shp = Path(cfg["ser_shapefile"]).expanduser()
    latest_year_path = str(resolve_latest_year_path(cfg))
    latest_agent_path = str(resolve_latest_agent_path(cfg))

    workers = int(cfg.get("workers", 8))
    include_forest = bool(cfg.get("include_forest_aggregate", True))
    n_boot = int(cfg.get("severity_n_boot", 200))
    tile_m = 1000.0 * float(cfg.get("severity_tile_km", 10))
    max_boot_pixels = int(cfg.get("severity_boot_max_pixels", 200_000))
    seed = int(cfg.get("seed", 0))
    before_clean_years = int(cfg.get("before_clean_years", 20))
    previous_min_gap = int(cfg.get("previous_min_gap", 2))
    previous_year_path = (
        str(resolve_previous_year_path(cfg)) if before_clean_years > 0 else None
    )
    min_dnbr = cfg.get("severity_min_dnbr")
    min_dnbr = None if min_dnbr is None else float(min_dnbr)
    dnbr_path = None
    if min_dnbr is not None:
        dnbr_path = str(resolve_latest_dnbr_path(cfg))
        check_same_grid(dnbr_path, tfv_path)
        print(f"Before and after cohorts: stand-replacing only, ΔNBR >= {min_dnbr} ({dnbr_path})")

    before_range = str(cfg["before_range"])
    windows: list[tuple[str, np.ndarray]] = []
    for key in ("after_range", "before_range"):
        label = str(cfg[key])
        _, _, years = parse_inclusive_year_range(label)
        windows.append((label, np.asarray(years, dtype=np.int32)))

    with rasterio.open(tfv_path) as src:
        raster_crs = src.crs
    if not ser_shp.is_file():
        raise FileNotFoundError(f"ser_shapefile required: {ser_shp}")
    gdf = read_ser_polygons(ser_shp, raster_crs)
    if max_polygons is not None:
        gdf = gdf.iloc[: int(max_polygons)].copy()

    jobs = [
        {
            "tfv_path": tfv_path,
            "agb_path": agb_path,
            "latest_year_path": latest_year_path,
            "latest_agent_path": latest_agent_path,
            "windows": windows,
            "before_range": before_range,
            "polygon": row.geometry,
            "square_id": row["square_id"],
            "include_forest": include_forest,
            "tile_m": tile_m,
            "n_boot": n_boot,
            "max_boot_pixels": max_boot_pixels,
            "seed": seed,
            "previous_year_path": previous_year_path,
            "before_clean_years": before_clean_years,
            "previous_min_gap": previous_min_gap,
            "dnbr_path": dnbr_path,
            "min_dnbr": min_dnbr,
        }
        for _, row in gdf.iterrows()
    ]

    out = output_path(cfg, "agb_stats")
    cfg["agb_stats_parquet"] = str(out)
    return run_polygon_jobs(
        worker=_process_ser_agb,
        jobs=jobs,
        workers=workers,
        output_path=out,
        desc="build_agb_stats",
    )
