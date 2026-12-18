"""Shared pieces: settings, paths, curves, forest mask, native GAMI grid and pixel → native cell."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer
from rasterio.warp import transform_bounds
from rasterio.windows import Window
from scipy.ndimage import binary_erosion

from lib.config import output_dir, raster_path, resolve_under, weights_dir
from lib.curves import column_table, curve_tables, curves_df, list_greco_ids, tfv_codes
from lib.gami_q.blend import Curves, permille
from lib.naming import weight_filename
from lib.raster.disturbance_year import keep_years

READ_THREADS = 6
PROJ_THREADS, PROJ_CHUNK = 8, 250_000  # pixel → native cell: pyproj releases the GIL; one Transformer per thread
ND = -9999  # int16 / int32 nodata of the 30 m rasters
NB = 31  # 10-yr age bins in the reports, last = 300+
HIST_LABELS = [f"{10 * i}-{10 * i + 9}" for i in range(NB - 1)] + ["300+"]


_PROJ_LOCAL = threading.local()
_PROJ_POOL = ThreadPoolExecutor(PROJ_THREADS)


def transform_xy(src: str, dst: str, x, y):
    """pyproj transform of points split over threads (one Transformer per thread and CRS pair); same values
    as one serial call."""
    def part(s):
        cache = _PROJ_LOCAL.__dict__.setdefault("tf", {})
        tf = cache.get((src, dst))
        if tf is None:
            tf = cache[(src, dst)] = Transformer.from_crs(src, dst, always_xy=True)
        return tf.transform(x[s], y[s])

    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    out = list(_PROJ_POOL.map(part, [slice(i, i + PROJ_CHUNK) for i in range(0, len(x), PROJ_CHUNK)]))
    if not out:
        return np.zeros(0), np.zeros(0)
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def settings(cfg: dict[str, Any]) -> dict[str, Any]:
    s = dict(bootstrap_csv="net_accumulation_curves_agb_greco_simple_bootstrap.csv",
             ref_min_age=40, min_n=5, levels=[[10, 15], [50, 75]], agb_rel_error=0.30,
             max_age=1000, weight_min_permille=20)
    s.update(cfg.get("gami_q") or {})
    if "gami_native" not in s:
        raise KeyError("gami_q.gami_native (GAMI v3.1 mean age, native EPSG:4326 grid) missing in config")
    return s


def hist10(t):
    """Counts of integer ages in 10-yr bins (NB, last = 300+)."""
    return np.bincount(np.minimum(np.asarray(t) // 10, NB - 1), minlength=NB)


def age_classes(share):
    """10-yr bin shares (HIST_LABELS order) → coarse age classes."""
    s = np.asarray(share, np.float64)
    return pd.Series({"0-19": s[:2].sum(), "20-39": s[2:4].sum(), "40-59": s[4:6].sum(), "60-99": s[6:10].sum(),
                      "100-149": s[10:15].sum(), "150+": s[15:].sum()})


def gami_path(cfg) -> Path:
    return Path(settings(cfg)["gami_native"]).expanduser()


def bootstrap_path(cfg) -> Path:
    return resolve_under(output_dir(cfg), settings(cfg)["bootstrap_csv"])


# ---------------------------------------------------------------- curves

def curves(cfg, gids) -> Curves:
    """P50 CR curves per GRECO × TFV (NaN where a pair has no curve; the blend skips that layer) and the
    clamp curves (P50 with the median c of the bootstrap draws)."""
    params = curve_tables(cfg, gids, 50)
    s = settings(cfg)
    return Curves(params, boot_c_table(cfg, gids, params[2]), s["max_age"], float(s["agb_rel_error"]),
                  age_max=column_table(cfg, gids, "age_max_supported"))


def boot_c_table(cfg, gids, PC):
    """Median bootstrap c per GRECO × TFV code (draws looked up under boot_source); best-fit c where a
    curve has no draws; NaN where there is no curve."""
    src = {(r.TFV, r.greco): str(r.boot_source) for r in curves_df(cfg).itertuples()}
    boot = pd.read_csv(bootstrap_path(cfg), dtype={"TFV": str, "greco": str})
    med = boot[boot.ok.astype(bool)].groupby(["TFV", "greco"]).c.median().to_dict()
    out = PC.astype(np.float64).copy()
    for gi, g in enumerate(gids):
        for code in np.flatnonzero(np.isfinite(PC[gi])):
            key = (str(code), g)
            v = med.get((key[0], src.get(key, g)), med.get(key))
            if v is not None and np.isfinite(v):
                out[gi, code] = v
    return out


# ---------------------------------------------------------------- 30 m inputs

class Inputs:
    """30 m readers: TFV, SER, AGB, latest disturbance year, GRECO weights.

    Forest pixel: valid TFV, valid AGB, a GRECO weight ≥ weight_min_permille in some GRECO, and not
    (AGB = 0 without a disturbance in the keep window, 2019–2021): AGB = 0 is kept only as a recent clear-cut.
    """

    def __init__(self, cfg):
        self.gids = list_greco_ids(cfg)
        self.keep = list(keep_years(cfg))
        self.min_permille = int(settings(cfg)["weight_min_permille"])
        self.tfv = rasterio.open(raster_path(cfg, "tfv"))
        self.ser = rasterio.open(raster_path(cfg, "ser"))
        self.agb = rasterio.open(raster_path(cfg, "agb"))
        self.dist = rasterio.open(raster_path(cfg, "disturbance_year"))
        self.wds = [rasterio.open(weights_dir(cfg) / weight_filename(g)) for g in self.gids]
        self.extent = greco_extents(cfg, self.gids, self.agb)
        self.pool = ThreadPoolExecutor(READ_THREADS)  # GDAL releases the GIL: one file per thread

    def forest(self, w, with_dist=False):
        """Forest pixels of window w: rows, cols, TFV codes, AGB (Mg/ha), GRECO weights (permille, GRECO × n),
        SER codes [, latest disturbance year (0 = none since 1985) with with_dist]."""
        tfv, ser, agb, dist = self.pool.map(lambda s: s.read(1, window=w), (self.tfv, self.ser, self.agb, self.dist))
        codes = tfv_codes(tfv, self.tfv.nodata, ser)
        y = agb.astype(np.float64)
        if self.agb.nodata is not None:
            y[y == self.agb.nodata] = np.nan
        fo = (codes >= 0) & np.isfinite(y)
        fo &= ~((y == 0) & ~np.isin(dist, self.keep))
        del tfv, agb
        iy, ix = np.nonzero(fo)
        r, c = iy + int(w.row_off), ix + int(w.col_off)

        def layer(li):
            r0, r1, c0, c1 = self.extent[li]
            r0, r1 = max(r0, int(w.row_off)), min(r1, int(w.row_off + w.height))
            c0, c1 = max(c0, int(w.col_off)), min(c1, int(w.col_off + w.width))
            if r0 >= r1 or c0 >= c1:
                return None  # GRECO weight is 0 on the whole window
            m = (r >= r0) & (r < r1) & (c >= c0) & (c < c1)
            v = self.wds[li].read(1, window=Window(c0, r0, c1 - c0, r1 - r0))[r[m] - r0, c[m] - c0]
            return m, permille(v, self.min_permille)

        wp = np.zeros((len(self.wds), len(iy)), np.uint16)
        for li, res in enumerate(self.pool.map(layer, range(len(self.wds)))):
            if res is not None:
                wp[li, res[0]] = res[1]
        k = (wp > 0).any(0)
        iy, ix, wp = iy[k], ix[k], wp[:, k]
        out = (iy, ix, codes[iy, ix].astype(np.int64), y[iy, ix], wp, ser[iy, ix].astype(np.int32))
        return out + (dist[iy, ix],) if with_dist else out

    def close(self):
        self.pool.shutdown()
        for s in [self.tfv, self.ser, self.agb, self.dist] + self.wds:
            s.close()


def greco_extents(cfg, gids, ref, margin_km=2.0):
    """30 m (row0, row1, col0, col1) outside which a GRECO weight is 0: polygon bounds ± max_distance_km
    (the soft edge of 00_build_greco_weights) + margin_km."""
    gdf = gpd.read_file(Path(cfg["greco_shapefile"]).expanduser()).to_crs(ref.crs)
    col = next(c for c in ("ser_num", "GRECO", "square_id") if c in gdf.columns)
    bounds = gdf.dissolve(by=col).bounds
    bounds.index = bounds.index.astype(str)
    buf = (float(cfg["max_distance_km"]) + margin_km) * 1000.0
    inv = ~ref.transform
    out = []
    for g in gids:
        x0, y0, x1, y1 = bounds.loc[g]
        ca, ra = inv * (x0 - buf, y1 + buf)
        cb, rb = inv * (x1 + buf, y0 - buf)
        out.append((max(0, int(np.floor(ra))), min(ref.height, int(np.ceil(rb))),
                    max(0, int(np.floor(ca))), min(ref.width, int(np.ceil(cb)))))
    return out


# ---------------------------------------------------------------- native grid

def native_subgrid(cfg, win30=None, margin=3):
    """Native GAMI row/col window (R0, C0, nr, nc) covering the 30 m domain (whole grid or a window)."""
    with rasterio.open(raster_path(cfg, "agb")) as s:
        tr30, H, W = s.transform, s.height, s.width
    r0, c0, h, w = win30 if win30 else (0, 0, H, W)
    x0, y1 = tr30 * (c0, r0)
    x1, y0 = tr30 * (c0 + w, r0 + h)
    lon0, lat0, lon1, lat1 = transform_bounds("EPSG:2154", "EPSG:4326", x0, y0, x1, y1, densify_pts=51)
    with rasterio.open(gami_path(cfg)) as g:
        inv = ~g.transform
        ca, ra = inv * (lon0, lat1)
        cb, rb = inv * (lon1, lat0)
        R0 = max(0, int(np.floor(ra)) - margin)
        C0 = max(0, int(np.floor(ca)) - margin)
        R1 = min(g.height, int(np.ceil(rb)) + margin)
        C1 = min(g.width, int(np.ceil(cb)) + margin)
    return R0, C0, R1 - R0, C1 - C0


class Grid:
    """30 m domain and its native sub-grid; a 30 m pixel belongs to the native cell holding its centre."""

    def __init__(self, cfg, win30=None):
        self.R0, self.C0, self.nr, self.nc = native_subgrid(cfg, win30)
        with rasterio.open(gami_path(cfg)) as g:
            self.gt = g.transform
        with rasterio.open(raster_path(cfg, "agb")) as s:
            self.tr30, H, W = s.transform, s.height, s.width
            self.prof30 = s.profile.copy()
        self.r0, self.c0, self.H, self.W = win30 if win30 else (0, 0, H, W)
        self.xs = self.tr30.c + (np.arange(self.c0, self.c0 + self.W) + 0.5) * self.tr30.a

    @property
    def native_window(self):
        return Window(self.C0, self.R0, self.nc, self.nr)

    def profile30(self, dtype="int16", nodata=ND, predictor=2):
        """GeoTIFF profile of a 30 m output on the window (tiled, deflate, compressed on all CPUs)."""
        tr = rasterio.windows.transform(Window(self.c0, self.r0, self.W, self.H), self.tr30)
        return dict(self.prof30, width=self.W, height=self.H, count=1, transform=tr, dtype=dtype, nodata=nodata,
                    compress="deflate", predictor=predictor, tiled=True, blockxsize=256, blockysize=256,
                    BIGTIFF="IF_SAFER", num_threads="ALL_CPUS")

    def strip(self, r, h):
        return Window(self.c0, self.r0 + r, self.W, h)

    def cells(self, r, iy, ix):
        """Flat native cell id (row-major on the sub-grid) of pixels (iy, ix) of the strip at row r; −1 outside."""
        y = self.tr30.f + (self.r0 + r + iy + 0.5) * self.tr30.e
        lon, lat = transform_xy("EPSG:2154", "EPSG:4326", self.xs[ix], y)
        cr = np.floor((self.gt.f - lat) / -self.gt.e).astype(np.int64) - self.R0
        cc = np.floor((lon - self.gt.c) / self.gt.a).astype(np.int64) - self.C0
        ok = (cr >= 0) & (cr < self.nr) & (cc >= 0) & (cc < self.nc)
        return np.where(ok, cr * self.nc + cc, -1)


def read_native(cfg, grid):
    """GAMI v3.1 on the native sub-grid: age (int16, 0 where none), valid, edge (valid cell with a non-valid
    cell among its 8 neighbours), the file profile, the sub-grid transform and its centre latitude."""
    with rasterio.open(gami_path(cfg)) as s:
        gm = s.read(1, window=grid.native_window)
        valid = (gm > 0) & (gm != s.nodata)
        prof, tr = s.profile.copy(), s.window_transform(grid.native_window)
        lat = s.xy(grid.R0 + grid.nr // 2, grid.C0)[1]
    edge = valid & ~binary_erosion(valid, structure=np.ones((3, 3), bool), border_value=1)
    return np.where(valid, gm, 0).astype(np.int16), valid, edge, prof, tr, lat


def weighted_quantiles(v, wt, qs):
    m = np.isfinite(v)
    v, wt = v[m], wt[m]
    if not len(v):
        return [np.nan] * len(qs)
    o = np.argsort(v)
    c = np.cumsum(wt[o])
    return [v[o][min(np.searchsorted(c, x * c[-1]), len(v) - 1)] for x in qs]
