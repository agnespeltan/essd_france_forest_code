"""Per-pixel AGB cache shared by the AGB stats (03) and the severity sensitivity (06).

The rasters are read once per SER: the disturbed pixels (forest agents 1–3 with a valid
AGB and a latest-disturbance year in the windows used) go to one parquet per SER, with the
year of the previous disturbance and the ΔNBR of the latest event. Each window, clean-filter
and ΔNBR variant is then computed from these files with the same rules as
``_process_ser_agb`` (window membership, the before-cohort AGB > 0 and clean filter, the
ΔNBR threshold, the forest aggregate, and the random-number order of the bootstrap), so the
result equals the direct build (``03 --no-cache``, ``06 --no-cache``). ``_manifest.json``
records what the cache was built from; it is rebuilt when an input changes.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio

from lib.raster.agb_stats import (
    _quantile_summary,
    stand_replacing,
    tile_ids,
)
from lib.raster.agent_stack import (
    AGENT_NODATA,
    YEAR_NODATA,
)
from lib.raster.geometry import polygon_to_raster_with_bbox
from lib.raster.jobs import run_polygon_jobs
from lib.raster.patches import _FOREST_TFV, _FOREST_TFV_ARR

PIXEL_FILE = "pixels_{sid}.parquet"
META_FILE = "meta_{sid}.parquet"
INDEX_FILE = "_index.parquet"
MANIFEST_FILE = "_manifest.json"

# Severity windows of the sensitivity (06). Those centred on 2020 leave 2020 out: before =
# the k years from 2021, after = the k years up to 2019 (k = 1, 2, 3). The pixel cache
# holds every latest-disturbance year of these windows and of the config windows, so 03
# and 06 share one cache.
SENSITIVITY_WINDOWS = (
    ("2021-2024", "2016-2019"),  # published
    ("2022-2024", "2015-2018"),
    ("2021-2023", "2017-2019"),  # k = 3, centred on 2020
    ("2023-2024", "2016-2019"),  # before window mostly after the bark-beetle peak
    ("2021-2021", "2019-2019"),  # k = 1, centred on 2020
    ("2021-2022", "2018-2019"),  # k = 2, centred on 2020
)


def _cache_polygon(
    *,
    cache_dir: str,
    tfv_path: str,
    agb_path: str,
    latest_year_path: str,
    latest_agent_path: str,
    previous_year_path: str | None,
    dnbr_path: str | None,
    polygon,
    square_id,
    years: list[int],
    tile_m: float,
) -> pd.DataFrame:
    """Write the disturbed pixels of one SER (and its TFV counts) to ``cache_dir``.

    An SER whose files are already complete is not read again (a run that stopped part-way
    resumes where it left off).
    """
    sid = str(square_id)
    pixel_path = Path(cache_dir) / PIXEL_FILE.format(sid=sid)
    meta_path = Path(cache_dir) / META_FILE.format(sid=sid)
    if pixel_path.is_file() and meta_path.is_file():
        try:
            return pd.DataFrame([{"grid": square_id, "n_pixels": len(pd.read_parquet(pixel_path))}])
        except Exception:  # truncated from an interrupted write: rebuild it
            pass
    polygon_raster, bbox_transform, bbox_window = polygon_to_raster_with_bbox(polygon, tfv_path)
    with rasterio.open(tfv_path) as src:
        tfv = src.read(1, window=bbox_window)
        base_mask = (tfv != src.nodata) & (polygon_raster == 1)
    tfv_on = tfv[base_mask].astype(np.int64, copy=False)
    counts = np.bincount(tfv_on) if tfv_on.size else np.zeros(1, dtype=np.int64)
    tfv_codes = np.flatnonzero(counts)
    meta = pd.DataFrame({
        "TFV": tfv_codes.astype(np.int64),
        "valid_pixel_count": counts[tfv_codes].astype(np.int64),
        "forest_pixel_count": int(np.isin(tfv_on, _FOREST_TFV_ARR).sum()),
    })
    meta.to_parquet(meta_path, index=False)

    with rasterio.open(agb_path) as src:
        agb = src.read(1, window=bbox_window).astype(float)
        if src.nodata is not None:
            agb = np.where(agb == src.nodata, np.nan, agb)
    with rasterio.open(latest_year_path) as src:
        latest = src.read(1, window=bbox_window).astype(np.int32)
        nd = src.nodata if src.nodata is not None else YEAR_NODATA
        latest = np.where(latest == nd, -1, latest)
    with rasterio.open(latest_agent_path) as src:
        agent = src.read(1, window=bbox_window)
        la_nodata = src.nodata if src.nodata is not None else AGENT_NODATA
    previous = np.full(tfv.shape, -1, dtype=np.int32)
    if previous_year_path:
        with rasterio.open(previous_year_path) as src:
            previous = src.read(1, window=bbox_window).astype(np.int32)
            nd = src.nodata if src.nodata is not None else YEAR_NODATA
            previous = np.where(previous == nd, -1, previous)
    dnbr = None
    if dnbr_path:
        with rasterio.open(dnbr_path) as src:
            dnbr = src.read(1, window=bbox_window).astype(np.int32)

    tiles = tile_ids(bbox_transform, polygon_raster.shape, tile_m)
    keep = (
        base_mask
        & (agent != la_nodata)
        & np.isin(agent, [1, 2, 3])
        & np.isin(latest, list(years))
        & np.isfinite(agb)
    )
    cols = {
        "TFV": tfv[keep].astype(np.int64),
        "agent": agent[keep].astype(np.int64),
        "agb": agb[keep],
        "latest": latest[keep],
        "previous": previous[keep],
        "tile": tiles[keep],
    }
    if dnbr is not None:
        cols["dnbr"] = dnbr[keep]
    pixels = pd.DataFrame(cols)
    pixels.to_parquet(pixel_path, index=False)
    return pd.DataFrame([{"grid": square_id, "n_pixels": len(pixels)}])


def window_years(windows) -> list[int]:
    """Sorted years covered by ``(before_range, after_range)`` labels (YYYY-YYYY)."""
    return sorted({y for pair in windows for label in pair
                   for y in range(int(str(label)[:4]), int(str(label)[-4:]) + 1)})


def default_cache_dir(cfg: dict[str, Any]) -> Path:
    return Path(cfg["output_dir"]).expanduser() / "sens_pixel_cache"


def default_cache_years(cfg: dict[str, Any]) -> list[int]:
    """Years of the sensitivity windows plus the configured before/after windows."""
    return window_years([*SENSITIVITY_WINDOWS, (cfg["before_range"], cfg["after_range"])])


def _cache_inputs(cfg: dict[str, Any], with_dnbr: bool) -> dict[str, str]:
    from lib.raster.agent_stack import (
        resolve_latest_agent_path,
        resolve_latest_dnbr_path,
        resolve_latest_year_path,
        resolve_previous_year_path,
    )

    rasters = cfg["rasters"]
    paths = {
        "tfv": Path(rasters["tfv"]).expanduser(),
        "agb": Path(rasters["agb"]).expanduser(),
        "ser_shapefile": Path(cfg["ser_shapefile"]).expanduser(),
        "latest_year": resolve_latest_year_path(cfg),
        "latest_agent": resolve_latest_agent_path(cfg),
        "previous_year": resolve_previous_year_path(cfg),
    }
    if with_dnbr:
        paths["dnbr"] = resolve_latest_dnbr_path(cfg)
    return {k: str(v) for k, v in paths.items()}


def _manifest(inputs: dict[str, str], years: list[int], max_polygons: int | None) -> dict:
    """What a cache was built from: input paths with size and mtime, years, polygons."""
    files = {}
    for key, path in inputs.items():
        st = Path(path).stat()
        files[key] = {"path": path, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return {"inputs": files, "years": sorted(int(y) for y in years),
            "max_polygons": max_polygons, "complete": False}


def _cache_matches(old: dict, new: dict) -> bool:
    """Same inputs (unchanged files), same polygons, and the old years cover the new ones."""
    return (
        old.get("inputs") == new["inputs"]
        and old.get("max_polygons") == new["max_polygons"]
        and set(new["years"]) <= set(old.get("years", []))
    )


def ensure_pixel_cache(
    cfg: dict[str, Any],
    years: list[int] | None = None,
    *,
    cache_dir: Path | None = None,
    max_polygons: int | None = None,
    with_dnbr: bool = True,
    rebuild: bool = False,
) -> Path:
    """Return the pixel-cache directory, (re)building it when needed.

    The cache is reused only if ``_manifest.json`` says it is complete and was built from
    the same files (size and modification time), polygons and a superset of ``years``. An
    interrupted build with a matching manifest resumes; anything else is wiped and rebuilt,
    so a cache never outlives a change of its input rasters.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir(cfg)
    years = sorted(set(years)) if years is not None else default_cache_years(cfg)
    new = _manifest(_cache_inputs(cfg, with_dnbr), years, max_polygons)
    man_path = cache_dir / MANIFEST_FILE
    old = json.loads(man_path.read_text()) if man_path.is_file() else {}
    if not rebuild and old and _cache_matches(old, new):
        if old.get("complete") and (cache_dir / INDEX_FILE).is_file():
            return cache_dir
        new["years"] = old["years"]  # resume the interrupted build with its own years
    else:
        if cache_dir.is_dir():
            n = 0
            for f in cache_dir.glob("*.parquet"):
                f.unlink()
                n += 1
            if n:
                print(f"pixel cache: removed {n} stale files in {cache_dir}", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    man_path.write_text(json.dumps(new, indent=1))
    build_pixel_cache(cfg, new["years"], cache_dir=cache_dir, max_polygons=max_polygons,
                      with_dnbr=with_dnbr)
    new["complete"] = True
    man_path.write_text(json.dumps(new, indent=1))
    return cache_dir


def build_agb_stats_cached(cfg: dict[str, Any], *, max_polygons: int | None = None,
                           rebuild_cache: bool = False) -> Path:
    """03 from the pixel cache: same stats as ``build_agb_stats``, one raster pass for 03 + 06."""
    from lib.config import output_path

    min_dnbr = cfg.get("severity_min_dnbr")
    cache_dir = ensure_pixel_cache(cfg, max_polygons=max_polygons, rebuild=rebuild_cache)
    out = build_stats_from_cache(
        cfg, cache_dir=cache_dir,
        before_range=str(cfg["before_range"]), after_range=str(cfg["after_range"]),
        clean_years=int(cfg.get("before_clean_years", 20)),
        min_dnbr=None if min_dnbr is None else float(min_dnbr),
        out=output_path(cfg, "agb_stats"),
    )
    cfg["agb_stats_parquet"] = str(out)
    return out


def build_pixel_cache(
    cfg: dict[str, Any],
    years: list[int],
    *,
    cache_dir: Path,
    max_polygons: int | None = None,
    with_dnbr: bool = True,
) -> Path:
    """Read the rasters once per SER and write the pixel cache for ``years``.

    Use ``ensure_pixel_cache``: this resumes from any SER files already in ``cache_dir``.
    """
    from lib.raster.agent_stack import (
        resolve_latest_agent_path,
        resolve_latest_dnbr_path,
        resolve_latest_year_path,
        resolve_previous_year_path,
    )
    from lib.raster.geometry import read_ser_polygons
    from lib.raster.agb_stats import check_same_grid

    rasters = cfg["rasters"]
    tfv_path = str(Path(rasters["tfv"]).expanduser())
    agb_path = str(Path(rasters["agb"]).expanduser())
    ser_shp = Path(cfg["ser_shapefile"]).expanduser()
    dnbr_path = None
    if with_dnbr:
        dnbr_path = str(resolve_latest_dnbr_path(cfg))
        check_same_grid(dnbr_path, tfv_path)
    with rasterio.open(tfv_path) as src:
        raster_crs = src.crs
    gdf = read_ser_polygons(ser_shp, raster_crs)
    if max_polygons is not None:
        gdf = gdf.iloc[: int(max_polygons)].copy()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tile_m = 1000.0 * float(cfg.get("severity_tile_km", 10))
    previous_path = str(resolve_previous_year_path(cfg))
    jobs = [
        {
            "cache_dir": str(cache_dir),
            "tfv_path": tfv_path,
            "agb_path": agb_path,
            "latest_year_path": str(resolve_latest_year_path(cfg)),
            "latest_agent_path": str(resolve_latest_agent_path(cfg)),
            "previous_year_path": previous_path,
            "dnbr_path": dnbr_path,
            "polygon": row.geometry,
            "square_id": row["square_id"],
            "years": [int(y) for y in sorted(set(years))],
            "tile_m": tile_m,
        }
        for _, row in gdf.iterrows()
    ]
    return run_polygon_jobs(
        worker=_cache_polygon,
        jobs=jobs,
        workers=int(cfg.get("workers", 8)),
        output_path=cache_dir / INDEX_FILE,
        desc="cache_agb_pixels",
    )


def _window_frame(
    pixels: pd.DataFrame,
    meta: pd.DataFrame,
    *,
    label: str,
    years: np.ndarray,
    is_before: bool,
    clean_years: int,
    previous_min_gap: int,
    min_dnbr: float | None,
    square_id,
    include_forest: bool,
    rng: np.random.Generator,
    n_boot: int,
    max_boot_pixels: int,
) -> list[pd.DataFrame]:
    """Stats rows of one window for one SER, as ``_process_ser_agb`` writes them."""
    latest = pixels["latest"].to_numpy()
    mask = np.isin(latest, list(years))
    if is_before:
        mask &= pixels["agb"].to_numpy() > 0
    if not mask.any():
        return []
    sub = pixels.loc[mask]
    lat = sub["latest"].to_numpy()
    prev_recent = np.zeros(len(sub), dtype=bool)
    if is_before and clean_years > 0:
        cutoff = int(min(years)) - int(clean_years)
        pv = sub["previous"].to_numpy()
        prev_recent = (pv >= cutoff) & (lat - pv >= int(previous_min_gap))
    dnbr_drop = np.zeros(len(sub), dtype=bool)
    if min_dnbr is not None:
        dnbr_drop = ~stand_replacing(sub["dnbr"].to_numpy(), min_dnbr)

    data = pd.DataFrame({
        "TFV": sub["TFV"].to_numpy(),
        "agent_class": np.where(sub["agent"].to_numpy() == 3, "harvest", "unplanned"),
        "agb": sub["agb"].to_numpy(),
        "tile": sub["tile"].to_numpy() if n_boot > 0 else 0,
        "prev_recent": prev_recent,
        "dnbr_drop": dnbr_drop,
    })
    tiles_on = n_boot > 0

    def _summary(g: pd.DataFrame) -> dict[str, float]:
        prev = g["prev_recent"].to_numpy()
        low = g["dnbr_drop"].to_numpy()
        keep = ~prev & ~low
        stats = _quantile_summary(
            g["agb"].to_numpy(dtype=float)[keep],
            g["tile"].to_numpy()[keep] if tiles_on else None,
            n_boot=n_boot,
            rng=rng,
            max_pixels=max_boot_pixels,
        )
        stats["n_dropped_prev"] = int(prev.sum())
        stats["n_dropped_dnbr"] = int((low & ~prev).sum())
        return stats

    vpc = dict(zip(meta["TFV"].astype(np.int64), meta["valid_pixel_count"].astype(np.int64)))
    forest_count = int(meta["forest_pixel_count"].iloc[0]) if len(meta) else 0
    results: list[pd.DataFrame] = []
    rows = []
    for (tfv_val, ac), g in data.groupby(["TFV", "agent_class"], sort=False):
        stats = _summary(g)
        stats.update({
            "TFV": tfv_val,
            "agent_class": ac,
            "year_range": label,
            "grid": square_id,
            "valid_pixel_count": int(vpc.get(int(tfv_val), 0)),
        })
        rows.append(stats)
    if rows:
        results.append(pd.DataFrame(rows))

    if include_forest:
        forest = data.loc[data["TFV"].isin(list(_FOREST_TFV))]
        if not forest.empty:
            f_rows = []
            for ac, g in forest.groupby("agent_class", sort=False):
                stats = _summary(g)
                stats.update({
                    "TFV": "Forest",
                    "agent_class": ac,
                    "year_range": label,
                    "grid": square_id,
                    "valid_pixel_count": forest_count,
                })
                f_rows.append(stats)
            results.append(pd.DataFrame(f_rows))
    return results


def _variant_polygon(
    *,
    cache_dir: str,
    square_id,
    windows: list[tuple[str, list[int]]],
    before_range: str,
    clean_years: int,
    previous_min_gap: int,
    min_dnbr: float | None,
    include_forest: bool,
    seed: int,
    n_boot: int,
    max_boot_pixels: int,
) -> pd.DataFrame:
    """Stats of one SER for one variant, from the cache (same rules as _process_ser_agb)."""
    sid = str(square_id)
    pixels = pd.read_parquet(Path(cache_dir) / PIXEL_FILE.format(sid=sid))
    meta = pd.read_parquet(Path(cache_dir) / META_FILE.format(sid=sid))
    if min_dnbr is None and "dnbr" in pixels.columns:
        pixels = pixels.drop(columns=["dnbr"])
    rng = np.random.default_rng([int(seed), int(square_id)])
    results: list[pd.DataFrame] = []
    for label, years in windows:
        results += _window_frame(
            pixels, meta,
            label=label,
            years=np.asarray(years, dtype=np.int32),
            is_before=label == before_range,
            clean_years=clean_years,
            previous_min_gap=previous_min_gap,
            min_dnbr=min_dnbr,
            square_id=square_id,
            include_forest=include_forest,
            rng=rng,
            n_boot=n_boot,
            max_boot_pixels=max_boot_pixels,
        )
    if not results:
        return pd.DataFrame()
    out = pd.concat(results, ignore_index=True)
    out["TFV"] = out["TFV"].astype(str)
    return out


def build_stats_from_cache(
    cfg: dict[str, Any],
    *,
    cache_dir: Path,
    before_range: str,
    after_range: str,
    clean_years: int,
    min_dnbr: float | None,
    out: Path,
) -> Path:
    """AGB year-range stats for one variant, computed from the pixel cache."""
    from lib.raster.geometry import parse_inclusive_year_range

    windows = []
    for label in (after_range, before_range):
        _, _, years = parse_inclusive_year_range(label)
        windows.append((label, [int(y) for y in years]))
    include_forest = bool(cfg.get("include_forest_aggregate", True))
    n_boot = int(cfg.get("severity_n_boot", 200))
    max_boot_pixels = int(cfg.get("severity_boot_max_pixels", 200_000))
    seed = int(cfg.get("seed", 0))
    previous_min_gap = int(cfg.get("previous_min_gap", 2))
    index = pd.read_parquet(Path(cache_dir) / INDEX_FILE)
    jobs = [
        {
            "cache_dir": str(cache_dir),
            "square_id": sid,
            "windows": windows,
            "before_range": before_range,
            "clean_years": int(clean_years),
            "previous_min_gap": previous_min_gap,
            "min_dnbr": min_dnbr,
            "include_forest": include_forest,
            "seed": seed,
            "n_boot": n_boot,
            "max_boot_pixels": max_boot_pixels,
        }
        for sid in index["grid"].tolist()
    ]
    return run_polygon_jobs(
        worker=_variant_polygon,
        jobs=jobs,
        workers=int(cfg.get("workers", 8)),
        output_path=out,
        desc=f"stats_from_cache {before_range}|{after_range} clean={clean_years} dnbr={min_dnbr}",
    )
