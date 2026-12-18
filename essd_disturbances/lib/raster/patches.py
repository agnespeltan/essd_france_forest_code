"""Build annual disturbance patch stats from the multilayer agent stack."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage

from lib.config import output_path
from lib.raster.agent_stack import (
    YEAR_NODATA,
    resolve_latest_dnbr_path,
    resolve_latest_year_path,
    stand_replacing,
)
from lib.raster.geometry import agent_band_index, polygon_to_raster_with_bbox, read_ser_polygons
from lib.raster.jobs import run_polygon_jobs

_CONNECTIVITY_8 = np.ones((3, 3), dtype=np.uint8)

# TFVs pooled into the synthetic "Forest" aggregate (exclude open/other codes)
_FOREST_TFV = frozenset(
    {
        1, 6, 9, 10, 14, 19, 49, 100, 111, 51, 52, 53, 57, 58, 81, 80, 61, 63, 64,
        91, 90, 200, 222, 310, 320, 401, 402, 403,
    }
)
_FOREST_TFV_ARR = np.fromiter(_FOREST_TFV, dtype=np.int64)

# Published patches, majority-TFV patches and the ΔNBR sensitivity: (patch_tfv_mode, min_dnbr)
ALL_PATCH_VARIANTS = [("split", None), ("majority", None),
                      ("split", 0.10), ("split", 0.27), ("split", 0.44)]


def _patch_stats_from_sizes(sizes: np.ndarray) -> tuple[int, float, float]:
    """patch_count, mean, std from component sizes (same variance as before)."""
    n = int(sizes.size)
    if n == 0:
        return 0, 0.0, 0.0
    total = float(sizes.sum())
    mean = total / n
    var = float(np.dot(sizes, sizes) / n) - (mean * mean)
    std = float(np.sqrt(var)) if var > 0 else 0.0
    return n, mean, std


def _component_stats(code: np.ndarray, n_g: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """8-connected patch count, mean and std size for each code value 1..n_g.

    Each group is labelled only inside its own bounding box (``find_objects``): its
    components lie inside that box, so the result is the same as labelling the full
    window, at a fraction of the cost when groups are small.
    """
    patch_count = np.zeros(n_g, dtype=np.int32)
    mean_size = np.zeros(n_g, dtype=np.float64)
    std_size = np.zeros(n_g, dtype=np.float64)
    for g, sl in enumerate(ndimage.find_objects(code, max_label=n_g)):
        if sl is None:
            continue
        labeled, nfeat = ndimage.label(code[sl] == (g + 1), structure=_CONNECTIVITY_8)
        if nfeat == 0:
            continue
        sizes = np.bincount(labeled.ravel(), minlength=nfeat + 1)[1:].astype(np.float64)
        patch_count[g], mean_size[g], std_size[g] = _patch_stats_from_sizes(sizes)
    return patch_count, mean_size, std_size


def group_patch_stats(
    tfv: np.ndarray,
    agent: np.ndarray,
    mask: np.ndarray,
) -> pd.DataFrame:
    """Vectorized pixel counts + 8-connected patch stats per (TFV, agent).

    Encodes groups with ``np.unique``, then one ``ndimage.label`` per group
    (required for equal-value connectivity) and ``bincount`` for sizes.
    """
    cols = [
        "TFV",
        "agent_class",
        "pixel_count",
        "patch_count",
        "mean_patch_size",
        "std_patch_size",
    ]
    if not np.any(mask):
        return pd.DataFrame(columns=cols)

    tfv_m = tfv[mask].astype(np.int64, copy=False)
    agent_m = agent[mask].astype(np.int64, copy=False)
    # Pack (tfv, agent) — agent is 1 or 3
    packed = (tfv_m << 2) | agent_m
    uniq_p, inv = np.unique(packed, return_inverse=True)
    n_g = int(uniq_p.size)
    pixel_count = np.bincount(inv, minlength=n_g)

    code = np.zeros(mask.shape, dtype=np.int32)
    code[mask] = inv + 1
    patch_count, mean_size, std_size = _component_stats(code, n_g)

    return pd.DataFrame(
        {
            "TFV": (uniq_p >> 2).astype(np.int64),
            "agent_class": (uniq_p & 3).astype(np.int64),
            "pixel_count": pixel_count,
            "patch_count": patch_count,
            "mean_patch_size": mean_size,
            "std_patch_size": std_size,
        }
    )


def majority_patch_stats(
    tfv: np.ndarray,
    agent: np.ndarray,
    mask: np.ndarray,
) -> pd.DataFrame:
    """Patch stats per (TFV, agent) with patches labelled per agent only.

    Each 8-connected patch of one agent gets the TFV held by most of its pixels, so a
    clear-cut that crosses a TFV boundary is one patch (``group_patch_stats`` splits it).
    ``pixel_count`` still counts each pixel under its own TFV, so disturbance rates are
    unchanged; only patch counts and sizes move.
    """
    cols = [
        "TFV",
        "agent_class",
        "pixel_count",
        "patch_count",
        "mean_patch_size",
        "std_patch_size",
    ]
    if not np.any(mask):
        return pd.DataFrame(columns=cols)

    tfv_m = tfv[mask].astype(np.int64, copy=False)
    agent_m = agent[mask].astype(np.int64, copy=False)
    packed = (tfv_m << 2) | agent_m
    uniq_p, pix = np.unique(packed, return_counts=True)
    pixel_df = pd.DataFrame(
        {"TFV": uniq_p >> 2, "agent_class": uniq_p & 3, "pixel_count": pix}
    )

    patch_rows = []
    for ag in np.unique(agent_m):
        sel = mask & (agent == ag)
        labeled, nfeat = ndimage.label(sel, structure=_CONNECTIVITY_8)
        if nfeat == 0:
            continue
        lab = labeled[sel].astype(np.int64)
        tv = tfv[sel].astype(np.int64)
        # Majority TFV per label: count (label, tfv) pairs, keep the largest per label
        pair = pd.DataFrame({"lab": lab, "tfv": tv}).value_counts().reset_index(name="n")
        pair = pair.sort_values(["lab", "n", "tfv"], ascending=[True, False, True])
        major = pair.drop_duplicates("lab").set_index("lab")["tfv"]
        sizes = np.bincount(lab, minlength=nfeat + 1)[1:].astype(np.float64)
        patch_rows.append(
            pd.DataFrame(
                {"TFV": major.reindex(np.arange(1, nfeat + 1)).to_numpy(), "agent_class": ag,
                 "size": sizes}
            )
        )
    if not patch_rows:
        return pd.DataFrame(columns=cols)
    patches = pd.concat(patch_rows, ignore_index=True)
    stats = []
    for (tv, ag), g in patches.groupby(["TFV", "agent_class"], sort=False):
        pc, mu, sd = _patch_stats_from_sizes(g["size"].to_numpy())
        stats.append({"TFV": tv, "agent_class": ag, "patch_count": pc,
                      "mean_patch_size": mu, "std_patch_size": sd})
    stats_df = pd.DataFrame(stats)
    out = pixel_df.merge(stats_df, on=["TFV", "agent_class"], how="left")
    # TFV×agent with pixels but no patch of its own majority: no patches, size undefined
    out["patch_count"] = out["patch_count"].fillna(0).astype(np.int32)
    return out[cols]


def agent_only_patch_stats(agent: np.ndarray, mask: np.ndarray) -> pd.DataFrame:
    """Patch stats grouped by agent only (Forest aggregate)."""
    cols = [
        "agent_class",
        "pixel_count",
        "patch_count",
        "mean_patch_size",
        "std_patch_size",
    ]
    if not np.any(mask):
        return pd.DataFrame(columns=cols)

    agent_m = agent[mask].astype(np.int64, copy=False)
    uniq, inv = np.unique(agent_m, return_inverse=True)
    n_g = int(uniq.size)
    pixel_count = np.bincount(inv, minlength=n_g)

    code = np.zeros(mask.shape, dtype=np.int32)
    code[mask] = inv + 1
    patch_count, mean_size, std_size = _component_stats(code, n_g)

    return pd.DataFrame(
        {
            "agent_class": uniq,
            "pixel_count": pixel_count,
            "patch_count": patch_count,
            "mean_patch_size": mean_size,
            "std_patch_size": std_size,
        }
    )


def _process_ser_patches(
    *,
    tfv_path: str,
    agent_path: str,
    agent_first_year: int,
    agent_nodata: int,
    year_start: int,
    year_end: int,
    polygon,
    square_id,
    include_forest: bool,
    variants: list[tuple[str, float | None]] = (("split", None),),
    latest_year_path: str | None = None,
    dnbr_path: str | None = None,
) -> pd.DataFrame:
    """Patch stats of one SER for every variant ``(patch_tfv_mode, min_dnbr)``.

    The rasters are read once; each variant only changes the pixel mask (ΔNBR) and the
    labelling (split / majority). Rows carry the variant index in ``_variant``.
    """
    polygon_raster, _, bbox_window = polygon_to_raster_with_bbox(polygon, tfv_path)

    with rasterio.open(tfv_path) as tfv_src:
        tfv = tfv_src.read(1, window=bbox_window)
        base_mask = (tfv != tfv_src.nodata) & (polygon_raster == 1)
    tfv_on = tfv[base_mask].astype(np.int64, copy=False)
    tfv_bincount = np.bincount(tfv_on) if tfv_on.size else np.zeros(1, dtype=np.int64)
    forest_pixel_count = int(np.isin(tfv_on, _FOREST_TFV_ARR).sum())
    forest_tfv = np.isin(tfv, _FOREST_TFV_ARR)

    # ΔNBR filter (sensitivity): a pixel whose latest event is in this year is dropped when
    # that event's ΔNBR is below ``min_dnbr`` (or missing). Earlier events of a pixel have no
    # ΔNBR on the TFV grid and stay unfiltered.
    thresholds = sorted({t for _, t in variants if t is not None})
    latest = None
    weak: dict[float, np.ndarray] = {}
    if thresholds:
        with rasterio.open(latest_year_path) as src:
            latest = src.read(1, window=bbox_window).astype(np.int32)
            nd = src.nodata if src.nodata is not None else YEAR_NODATA
            latest = np.where(latest == nd, -1, latest)
        with rasterio.open(dnbr_path) as src:
            dnbr = src.read(1, window=bbox_window).astype(np.int32)
        weak = {t: ~stand_replacing(dnbr, t) for t in thresholds}
        del dnbr

    results: list[pd.DataFrame] = []
    with rasterio.open(agent_path) as agent_src:
        nodata = agent_src.nodata if agent_src.nodata is not None else agent_nodata
        for year in range(year_start, year_end + 1):
            band = agent_band_index(year, agent_first_year)
            if band < 1 or band > agent_src.count:
                continue
            agent = agent_src.read(band, window=bbox_window)
            # Collapse fire (2) into natural (1); keep harvest (3)
            agent_work = np.where(agent == 2, 1, agent)
            mask_all = base_mask & (agent != nodata) & np.isin(agent_work, [1, 3])
            if not mask_all.any():
                continue
            masks: dict[float | None, np.ndarray] = {None: mask_all}
            if thresholds:
                event_here = latest == year
                for t in thresholds:
                    masks[t] = mask_all & ~(event_here & weak[t])

            for vi, (mode, thr) in enumerate(variants):
                mask_valid = masks[thr]
                stats_fn = majority_patch_stats if mode == "majority" else group_patch_stats
                summary = stats_fn(tfv, agent_work, mask_valid)
                if summary.empty:
                    continue
                summary["year"] = year
                summary["grid"] = square_id
                tfv_ids = summary["TFV"].to_numpy(dtype=np.int64)
                vpc = np.zeros(len(summary), dtype=np.int64)
                ok = (tfv_ids >= 0) & (tfv_ids < len(tfv_bincount))
                vpc[ok] = tfv_bincount[tfv_ids[ok]]
                summary["valid_pixel_count"] = vpc
                summary["_variant"] = vi
                results.append(summary)

                if include_forest:
                    forest_summary = agent_only_patch_stats(agent_work, mask_valid & forest_tfv)
                    if not forest_summary.empty:
                        forest_summary["TFV"] = "Forest"
                        forest_summary["year"] = year
                        forest_summary["grid"] = square_id
                        forest_summary["valid_pixel_count"] = forest_pixel_count
                        forest_summary["_variant"] = vi
                        results.append(forest_summary)

    if not results:
        return pd.DataFrame()
    out = pd.concat(results, ignore_index=True)
    out["TFV"] = out["TFV"].astype(str)
    out["agent_class"] = out["agent_class"].astype(str)
    return out


def patches_variant_path(cfg: dict[str, Any], mode: str = "split", min_dnbr: float | None = None) -> Path:
    """Output parquet of one patch variant (``*_majority``, ``*_dnbrNN`` suffixes)."""
    out = output_path(cfg, "patches")
    if mode == "majority":
        out = out.with_name(out.stem + "_majority" + out.suffix)
    if min_dnbr is not None:
        out = out.with_name(f"{out.stem}_dnbr{int(round(min_dnbr * 100)):02d}{out.suffix}")
    return out


def build_patches(
    cfg: dict[str, Any],
    *,
    max_polygons: int | None = None,
    variants: list[tuple[str, float | None]] | None = None,
) -> Path:
    """Build patches parquet(s) from multilayer agent + TFV + SER shapefile.

    ``variants`` is a list of ``(patch_tfv_mode, min_dnbr)``; all are built in one pass over
    the rasters and written to their own file. By default, the single variant set by
    ``patch_tfv_mode`` and ``patch_min_dnbr`` in ``cfg``. Returns the first variant's path.
    """
    rasters = cfg["rasters"]
    tfv_path = str(Path(rasters["tfv"]).expanduser())
    agent_path = str(Path(rasters["agent_multilayer"]).expanduser())
    ser_shp = Path(cfg["ser_shapefile"]).expanduser()

    if variants is None:
        min_dnbr = cfg.get("patch_min_dnbr")
        variants = [(str(cfg.get("patch_tfv_mode", "split")),
                     None if min_dnbr is None else float(min_dnbr))]
    variants = [(m, None if t is None else float(t)) for m, t in variants]
    for mode, _ in variants:
        if mode not in ("split", "majority"):
            raise ValueError(f"patch_tfv_mode must be split or majority, got {mode!r}")
    if len(set(variants)) != len(variants):
        raise ValueError(f"duplicate patch variants: {variants}")

    latest_year_path = dnbr_path = None
    if any(t is not None for _, t in variants):
        from lib.raster.agb_stats import check_same_grid  # avoids a circular import

        latest_year_path = str(resolve_latest_year_path(cfg))
        dnbr_path = str(resolve_latest_dnbr_path(cfg))
        check_same_grid(dnbr_path, tfv_path)
        check_same_grid(latest_year_path, tfv_path)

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
            "agent_path": agent_path,
            "agent_first_year": int(cfg.get("agent_first_year", 1985)),
            "agent_nodata": int(cfg.get("agent_nodata", 255)),
            "year_start": int(cfg["year_start"]),
            "year_end": int(cfg["year_end"]),
            "polygon": row.geometry,
            "square_id": row["square_id"],
            "include_forest": bool(cfg.get("include_forest_aggregate", True)),
            "variants": variants,
            "latest_year_path": latest_year_path,
            "dnbr_path": dnbr_path,
        }
        for _, row in gdf.iterrows()
    ]

    paths = [patches_variant_path(cfg, m, t) for m, t in variants]
    cfg["patches_parquet"] = str(paths[0])
    run_polygon_jobs(
        worker=_process_ser_patches,
        jobs=jobs,
        workers=int(cfg.get("workers", 8)),
        output_path=paths[0],
        desc="build_patches",
        split_col="_variant",
        split_paths=dict(enumerate(paths)),
    )
    return paths[0]
