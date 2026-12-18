"""Agent multilayer → single-band latest year + latest agent (DEFLATE caches).

Same approach as essd_growth_curves: one multi-band read per tile, fill
newest→oldest. Year and agent maps are written in the same pass so they stay
pixel-aligned.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import rasterio

# Nodata for the derived single-band year GeoTIFF
YEAR_NODATA = 0
# Nodata for the derived single-band agent GeoTIFF (matches agent stack)
AGENT_NODATA = 255
# Derived latest-event ΔNBR GeoTIFF: int16, ΔNBR × DNBR_SCALE, positive = loss
DNBR_NODATA = -32768
DNBR_SCALE = 1000


def agent_stack_options(cfg: dict[str, Any]) -> dict[str, Any]:
    """Read agent-stack knobs from config (with defaults)."""
    return {
        "first_year": int(cfg.get("agent_first_year", 1985)),
        # Inclusive last calendar year kept in the year / agent maps
        "max_year": int(cfg.get("agent_last_year", cfg.get("year_end", 2024))),
        "nodata": int(cfg.get("agent_nodata", 255)),
        "min_valid_value": int(cfg.get("agent_min_valid_value", 1)),
    }


def default_latest_year_path(cfg: dict[str, Any], max_year: int | None = None) -> Path:
    """Path for the derived latest-year GeoTIFF."""
    if max_year is None:
        max_year = int(agent_stack_options(cfg)["max_year"])
    rasters = cfg.get("rasters") or {}
    if rasters.get("disturbance_year"):
        return Path(rasters["disturbance_year"]).expanduser()
    name = cfg.get(
        "latest_year_raster",
        f"latest_disturbance_year_le{int(max_year)}_30m.tif",
    )
    return Path(cfg["output_dir"]).expanduser() / name


def default_latest_agent_path(cfg: dict[str, Any], max_year: int | None = None) -> Path:
    """Path for the derived latest-agent GeoTIFF (agent at the latest year)."""
    if max_year is None:
        max_year = int(agent_stack_options(cfg)["max_year"])
    rasters = cfg.get("rasters") or {}
    if rasters.get("disturbance_agent"):
        return Path(rasters["disturbance_agent"]).expanduser()
    name = cfg.get(
        "latest_agent_raster",
        f"latest_disturbance_agent_le{int(max_year)}_30m.tif",
    )
    return Path(cfg["output_dir"]).expanduser() / name


def default_previous_year_path(cfg: dict[str, Any], max_year: int | None = None) -> Path:
    """Path for the derived previous-year GeoTIFF (second most recent disturbance year)."""
    if max_year is None:
        max_year = int(agent_stack_options(cfg)["max_year"])
    rasters = cfg.get("rasters") or {}
    if rasters.get("previous_disturbance_year"):
        return Path(rasters["previous_disturbance_year"]).expanduser()
    name = cfg.get(
        "previous_year_raster",
        f"previous_disturbance_year_le{int(max_year)}_30m.tif",
    )
    return Path(cfg["output_dir"]).expanduser() / name


def resolve_previous_year_path(cfg: dict[str, Any]) -> Path:
    """Return existing previous-year GeoTIFF, or raise (run ``00 --force`` first)."""
    path = default_previous_year_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"Previous-year raster not found: {path}\n"
            "Run: python3 00_materialize_latest_year.py --force  "
            "(or set before_clean_years: 0)"
        )
    return path


def default_latest_dnbr_path(cfg: dict[str, Any], max_year: int | None = None) -> Path:
    """Path for the derived ΔNBR of the latest event (same grid as the year map)."""
    if max_year is None:
        max_year = int(agent_stack_options(cfg)["max_year"])
    rasters = cfg.get("rasters") or {}
    if rasters.get("latest_dnbr"):
        return Path(rasters["latest_dnbr"]).expanduser()
    name = cfg.get("latest_dnbr_raster", f"latest_dnbr_le{int(max_year)}_30m.tif")
    return Path(cfg["output_dir"]).expanduser() / name


def resolve_latest_dnbr_path(cfg: dict[str, Any]) -> Path:
    """Return existing latest-event ΔNBR GeoTIFF, or raise (run ``00`` first)."""
    path = default_latest_dnbr_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"Latest-event ΔNBR raster not found: {path}\n"
            "Set rasters.dnbr_stack and run: python3 00_materialize_latest_year.py --force"
        )
    return path


def resolve_latest_year_path(cfg: dict[str, Any]) -> Path:
    """Return existing year GeoTIFF, or raise (run ``00`` first)."""
    path = default_latest_year_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"Latest-year raster not found: {path}\n"
            "Run: python3 00_materialize_latest_year.py --config config.yaml"
        )
    return path


def resolve_latest_agent_path(cfg: dict[str, Any]) -> Path:
    """Return existing agent GeoTIFF, or raise (run ``00`` first)."""
    path = default_latest_agent_path(cfg)
    if not path.is_file():
        raise FileNotFoundError(
            f"Latest-agent raster not found: {path}\n"
            "Run: python3 00_materialize_latest_year.py --config config.yaml"
        )
    return path


def _block_size_for(src: rasterio.DatasetReader, block_size: int) -> int:
    bs = min(int(block_size), src.width, src.height)
    for cand in (1024, 512, 256):
        if cand <= bs:
            return cand
    return bs


def materialize_latest_maps(
    stack_path: str | Path,
    year_path: str | Path,
    agent_path: str | Path,
    *,
    first_year: int = 1985,
    max_year: int = 2024,
    nodata: int = 255,
    min_valid_value: int = 1,
    block_size: int = 1024,
    previous_path: str | Path | None = None,
) -> tuple[Path, Path]:
    """
    Block-wise reduce agent multilayer → year + agent DEFLATE GeoTIFFs.

    Keeps the latest valid agent year with ``first_year <= year <= max_year``.
    Per tile: one multi-band GDAL read, then fill newest→oldest in NumPy.
    Year and agent stay pixel-aligned (same fill mask). With ``previous_path``, the
    second most recent disturbance year (``uint16``, 0 = none) is written in the same pass.
    """
    stack_path = Path(stack_path)
    year_path = Path(year_path)
    agent_path = Path(agent_path)
    year_path.parent.mkdir(parents=True, exist_ok=True)
    agent_path.parent.mkdir(parents=True, exist_ok=True)
    prev_path = Path(previous_path) if previous_path is not None else None

    year_tmp = year_path.with_suffix(year_path.suffix + ".tmp")
    agent_tmp = agent_path.with_suffix(agent_path.suffix + ".tmp")
    prev_tmp = prev_path.with_suffix(prev_path.suffix + ".tmp") if prev_path else None
    for tmp in (year_tmp, agent_tmp, prev_tmp):
        if tmp is None:
            continue
        if tmp.exists():
            tmp.unlink()

    with rasterio.Env(GDAL_CACHEMAX=256, GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(stack_path) as src:
            bs = _block_size_for(src, block_size)
            year_profile = {
                "driver": "GTiff",
                "height": src.height,
                "width": src.width,
                "count": 1,
                "dtype": "uint16",
                "crs": src.crs,
                "transform": src.transform,
                "nodata": YEAR_NODATA,
                "compress": "deflate",
                "zlevel": 2,
                "predictor": 2,
                "tiled": True,
                "blockxsize": bs,
                "blockysize": bs,
                "BIGTIFF": "IF_SAFER",
                "NUM_THREADS": "ALL_CPUS",
            }
            agent_profile = {
                **year_profile,
                "dtype": "uint8",
                "nodata": AGENT_NODATA,
                "predictor": 1,
            }
            # Newest first; inclusive max_year
            band_years = [
                (b, first_year + b - 1)
                for b in range(1, src.count + 1)
                if first_year <= first_year + b - 1 <= max_year
            ]
            band_years.reverse()
            if not band_years:
                raise ValueError(
                    f"No agent bands with {first_year} <= year <= {max_year} "
                    f"(count={src.count})"
                )
            indexes = [b for b, _ in band_years]
            years = np.asarray([y for _, y in band_years], dtype=np.uint16)

            print(
                f"Materializing latest year+agent <= {max_year} "
                f"({len(indexes)} bands / 1 multi-read per tile, "
                f"tiles {bs}×{bs}, DEFLATE z=2)\n"
                f"  {stack_path}\n"
                f"  → {year_path}\n"
                f"  → {agent_path}",
                flush=True,
            )
            n_blocks = 0
            prev_dst = rasterio.open(prev_tmp, "w", **year_profile) if prev_tmp else None
            with (
                rasterio.open(year_tmp, "w", **year_profile) as year_dst,
                rasterio.open(agent_tmp, "w", **agent_profile) as agent_dst,
            ):
                for _, window in year_dst.block_windows(1):
                    stack = src.read(indexes, window=window)
                    n_b, height, width = stack.shape
                    latest_year = np.zeros((height, width), dtype=np.uint16)
                    latest_agent = np.full(
                        (height, width), AGENT_NODATA, dtype=np.uint8
                    )
                    empty = np.ones((height, width), dtype=bool)
                    prev_year = np.zeros((height, width), dtype=np.uint16)
                    prev_empty = np.ones((height, width), dtype=bool)

                    for i in range(n_b):
                        need_prev = prev_dst is not None and prev_empty.any()
                        if not empty.any() and not need_prev:
                            break
                        band = stack[i]
                        hit = (band != nodata) & (band >= min_valid_value)
                        if need_prev:
                            # Pixels already filled by a newer year: this is their previous one
                            second = prev_empty & ~empty & hit
                            prev_year[second] = years[i]
                            prev_empty[second] = False
                        valid = empty & hit
                        latest_year[valid] = years[i]
                        latest_agent[valid] = band[valid].astype(np.uint8, copy=False)
                        empty[valid] = False

                    latest_year[empty] = YEAR_NODATA
                    year_dst.write(latest_year, 1, window=window)
                    agent_dst.write(latest_agent, 1, window=window)
                    if prev_dst is not None:
                        prev_dst.write(prev_year, 1, window=window)
                    del stack, latest_year, latest_agent, empty
                    n_blocks += 1
                    if n_blocks % 200 == 0:
                        print(f"  … {n_blocks} tiles", flush=True)

            if prev_dst is not None:
                prev_dst.close()

    year_tmp.replace(year_path)
    agent_tmp.replace(agent_path)
    if prev_tmp is not None:
        prev_tmp.replace(prev_path)
        print(f"Wrote {prev_path}", flush=True)
    print(
        f"Wrote {year_path} ({year_path.stat().st_size / 1e6:.1f} MB)\n"
        f"Wrote {agent_path} ({agent_path.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )
    return year_path, agent_path


def materialize_latest_dnbr(
    dnbr_stack_path: str | Path,
    year_path: str | Path,
    out_path: str | Path,
    *,
    first_year: int = 1985,
    stack_scale: float = 1000.0,
    block_size: int = 1024,
) -> Path:
    """ΔNBR of each pixel's latest event, on the grid of the latest-year map.

    ``dnbr_stack_path``: one band per year from ``first_year`` (EFDA severity stack,
    ΔNBR × ``stack_scale``, positive = loss), in any CRS. It is read through a
    nearest-neighbour WarpedVRT onto the year map's grid, the same resampling as the
    agent stack, so each pixel takes the ΔNBR of the band of its latest year. Output:
    int16, ΔNBR × DNBR_SCALE (positive = loss), DNBR_NODATA where there is no event or
    no ΔNBR. Per tile only the bands of the years present are read. A stack already on
    the year map's grid is read directly (no warp); use the stack warped together with the
    agent stack, so both pick the same source pixels.
    """
    from contextlib import nullcontext

    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    if tmp.exists():
        tmp.unlink()
    factor = DNBR_SCALE / float(stack_scale)
    n_event = n_hit = 0
    with rasterio.Env(GDAL_CACHEMAX=512, GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(year_path) as ysrc, rasterio.open(dnbr_stack_path) as dsrc:
            src_nodata = dsrc.nodata
            bs = _block_size_for(ysrc, block_size)
            profile = {
                "driver": "GTiff", "height": ysrc.height, "width": ysrc.width, "count": 1,
                "dtype": "int16", "crs": ysrc.crs, "transform": ysrc.transform,
                "nodata": DNBR_NODATA, "compress": "deflate", "zlevel": 2, "predictor": 2,
                "tiled": True, "blockxsize": bs, "blockysize": bs, "BIGTIFF": "IF_SAFER",
            }
            same_grid = (dsrc.crs == ysrc.crs and dsrc.transform == ysrc.transform
                         and dsrc.shape == ysrc.shape)
            vrt_ctx = nullcontext(dsrc) if same_grid else WarpedVRT(
                dsrc, crs=ysrc.crs, transform=ysrc.transform, width=ysrc.width,
                height=ysrc.height, resampling=Resampling.nearest,
                src_nodata=src_nodata, nodata=src_nodata,
            )
            with vrt_ctx as vrt, rasterio.open(tmp, "w", **profile) as dst:
                dst.update_tags(source_stack=str(Path(dnbr_stack_path).resolve()))
                print(f"Materializing latest-event ΔNBR\n  {dnbr_stack_path}\n  → {out_path}",
                      flush=True)
                n_blocks = 0
                for _, window in dst.block_windows(1):
                    year = ysrc.read(1, window=window)
                    out = np.full(year.shape, DNBR_NODATA, dtype=np.int16)
                    years = [int(y) for y in np.unique(year) if y != YEAR_NODATA]
                    bands = [y - first_year + 1 for y in years if 1 <= y - first_year + 1 <= dsrc.count]
                    if bands:
                        stack = vrt.read(bands, window=window)
                        for i, b in enumerate(bands):
                            m = year == (b + first_year - 1)
                            v = stack[i][m]
                            ok = v != src_nodata if src_nodata is not None else np.ones(v.shape, bool)
                            vals = np.full(v.shape, DNBR_NODATA, dtype=np.int16)
                            vals[ok] = np.clip(np.round(v[ok] * factor), -32767, 32767).astype(np.int16)
                            out[m] = vals
                    ev = year != YEAR_NODATA
                    n_event += int(ev.sum())
                    n_hit += int((ev & (out != DNBR_NODATA)).sum())
                    dst.write(out, 1, window=window)
                    n_blocks += 1
                    if n_blocks % 200 == 0:
                        print(f"  … {n_blocks} tiles", flush=True)
    tmp.replace(out_path)
    share = n_hit / n_event if n_event else float("nan")
    print(f"Wrote {out_path}: ΔNBR found for {100 * share:.2f} % of {n_event} disturbed pixels",
          flush=True)
    return out_path


def _dnbr_source(path: Path) -> str | None:
    """Stack a latest-event ΔNBR raster was built from (GeoTIFF tag), if recorded."""
    with rasterio.open(path) as src:
        return src.tags().get("source_stack")


def materialize_from_config(cfg: dict[str, Any], *, force: bool = False) -> tuple[Path, Path]:
    """Build or reuse the latest-year and latest-agent GeoTIFFs from config."""
    opts = agent_stack_options(cfg)
    max_year = int(opts["max_year"])
    year_out = default_latest_year_path(cfg, max_year)
    agent_out = default_latest_agent_path(cfg, max_year)
    prev_out = default_previous_year_path(cfg, max_year)
    stack = Path(cfg["rasters"]["agent_multilayer"]).expanduser()
    if not stack.is_file():
        raise FileNotFoundError(f"Agent multilayer not found: {stack}")
    force = force or bool(cfg.get("force_rebuild_latest_year", False))
    stack_mtime = stack.stat().st_mtime
    year_ok = (
        year_out.is_file()
        and not force
        and year_out.stat().st_mtime >= stack_mtime
    )
    agent_ok = (
        agent_out.is_file()
        and not force
        and agent_out.stat().st_mtime >= stack_mtime
    )
    prev_ok = (
        prev_out.is_file()
        and not force
        and prev_out.stat().st_mtime >= stack_mtime
    )
    if not (year_ok and agent_ok and prev_ok):
        materialize_latest_maps(
            stack,
            year_out,
            agent_out,
            first_year=int(opts["first_year"]),
            max_year=max_year,
            nodata=int(opts["nodata"]),
            min_valid_value=int(opts["min_valid_value"]),
            block_size=int(cfg.get("latest_year_block_size", 1024)),
            previous_path=prev_out,
        )
    else:
        print(f"Using existing:\n  {year_out}\n  {agent_out}\n  {prev_out}")
    dnbr_stack = (cfg.get("rasters") or {}).get("dnbr_stack")
    if dnbr_stack:
        dnbr_out = default_latest_dnbr_path(cfg, max_year)
        dnbr_ok = (
            dnbr_out.is_file() and not force
            and dnbr_out.stat().st_mtime >= year_out.stat().st_mtime
            and _dnbr_source(dnbr_out) == str(Path(dnbr_stack).expanduser().resolve())
        )
        if dnbr_ok:
            print(f"Using existing: {dnbr_out}")
        else:
            materialize_latest_dnbr(
                Path(dnbr_stack).expanduser(), year_out, dnbr_out,
                first_year=int(cfg.get("dnbr_stack_first_year", opts["first_year"])),
                stack_scale=float(cfg.get("dnbr_stack_scale", 1000)),
                block_size=int(cfg.get("latest_year_block_size", 1024)),
            )
    return year_out, agent_out


def stand_replacing(dnbr_values, min_dnbr: float, dnbr_scale: float = DNBR_SCALE) -> np.ndarray:
    """True where ΔNBR >= ``min_dnbr`` (values = ΔNBR × ``dnbr_scale``, positive = loss).

    Integer comparison (value >= thr·scale). Masked or nodata values (no ΔNBR) count as
    not stand-replacing.
    """
    limit = int(round(float(min_dnbr) * float(dnbr_scale)))
    data = np.ma.getdata(dnbr_values)
    masked = np.ma.getmaskarray(dnbr_values) | (data == DNBR_NODATA)
    return ~masked & (data >= limit)
