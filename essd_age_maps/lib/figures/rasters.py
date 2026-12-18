"""One pass over the published rasters for the figures: per ~5 km block the median age and median std of stand and
biomass, their forest pixel count and the count of known-age pixels; per map the joint histogram age (1 yr) × std
(1 yr); per map, GRECO (dominant soft weight) and TFV code the 1-yr histograms of the age, of max(age − std, 0) and
of age + std (the curves and bands of the distribution figures). Cached in figures_cache.npz."""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

from lib import products
from lib.config import raster_path, weights_dir
from lib.curves import TFV_GROUP, list_greco_ids, tfv_codes
from lib.figures.common import cache_dir, settings
from lib.naming import weight_filename

NA = 301  # age / std bins of 1 yr, last = ≥ 300
MAPS = ("stand", "biomass")


def _block_median(h):
    """Median bin per row of a (n, NA) histogram; −1 where empty."""
    c = np.cumsum(h, 1)
    tot = c[:, -1]
    med = np.argmax(c >= 0.5 * tot[:, None], 1)
    return np.where(tot > 0, med, -1)


def build(cfg, rows=None):
    s = settings(cfg)
    b = int(s["block_px"])
    with rasterio.open(products.path(cfg, "stand", create=False)) as f:
        H, W, tr, crs = f.height, f.width, f.transform, f.crs
    nbr, nbc = -(-H // b), -(-W // b)
    med = {m: np.full((nbr, nbc), -1, np.int16) for m in MAPS}
    med_sd = {m: np.full((nbr, nbc), -1, np.int16) for m in MAPS}
    n_forest = np.zeros((nbr, nbc), np.int32)
    n_known = np.zeros((nbr, nbc), np.int32)
    joint = {m: np.zeros((NA, NA), np.int64) for m in MAPS}
    gids = list_greco_ids(cfg)
    codes = np.array(sorted(TFV_GROUP), np.int64)
    lut = np.full(512, len(codes), np.int64)  # other codes → last index
    lut[codes] = np.arange(len(codes))
    nc = len(codes) + 1
    ng = len(gids)
    groups = np.zeros((len(MAPS), 3, ng, nc, NA), np.int64)  # variant: age − std, age, age + std
    with ExitStack() as st:
        src = {(m, p): st.enter_context(rasterio.open(products.path(cfg, m, p, create=False)))
               for m in MAPS for p in ("", "sd")}
        kn = st.enter_context(rasterio.open(products.folder(cfg, "stand", create=False) / "known_age_30m.tif"))
        tfv = st.enter_context(rasterio.open(raster_path(cfg, "tfv")))
        ser = st.enter_context(rasterio.open(raster_path(cfg, "ser")))
        wds = [st.enter_context(rasterio.open(weights_dir(cfg) / weight_filename(g))) for g in gids]
        for br in tqdm(range(nbr), desc="figure tables (5 km blocks)"):
            r0 = br * b
            h = min(b, H - r0)
            win = Window(0, r0, W, h)
            col = np.broadcast_to(np.arange(W) // b, (h, W))
            forest = src[("stand", "")].read(1, window=win) >= 0
            if forest.any():
                iy, ix = np.nonzero(forest)
                ci = lut[np.maximum(tfv_codes(tfv.read(1, window=win), tfv.nodata, ser.read(1, window=win))[iy, ix], 0)]
                wt = np.stack([w.read(1, window=win)[iy, ix] for w in wds])
                cell = (np.where(np.isfinite(wt), wt, 0).argmax(0) * nc + ci) * NA
            for k, m in enumerate(MAPS):
                a, sd = src[(m, "")].read(1, window=win), src[(m, "sd")].read(1, window=win)
                if forest.any():
                    v, e = a[iy, ix].astype(np.int64), np.maximum(sd[iy, ix], 0).astype(np.int64)
                    ok = v >= 0
                    for j, x in enumerate((np.maximum(v - e, 0), v, v + e)):
                        groups[k, j] += np.bincount(cell[ok] + np.minimum(x[ok], NA - 1),
                                                    minlength=ng * nc * NA).reshape(ng, nc, NA)
                ok = a >= 0
                ai = np.minimum(a[ok], NA - 1).astype(np.int64)
                si = np.minimum(np.maximum(sd[ok], 0), NA - 1).astype(np.int64)
                cb = col[ok].astype(np.int64)
                ha = np.bincount(cb * NA + ai, minlength=nbc * NA).reshape(nbc, NA)
                hs = np.bincount(cb * NA + si, minlength=nbc * NA).reshape(nbc, NA)
                med[m][br] = _block_median(ha)
                med_sd[m][br] = _block_median(hs)
                joint[m] += np.bincount(ai * NA + si, minlength=NA * NA).reshape(NA, NA)
                if m == "stand":
                    n_forest[br] = ha.sum(1)
            k = kn.read(1, window=win) >= 0
            n_known[br] = np.bincount(col[k], minlength=nbc)
    out = cache_dir(cfg) / "figures_cache.npz"
    np.savez_compressed(out, block_px=b, transform=np.array(tr)[:6], crs=str(crs), shape=(H, W), n_forest=n_forest,
                        n_known=n_known, **{f"med_{m}": med[m] for m in MAPS},
                        **{f"medsd_{m}": med_sd[m] for m in MAPS}, **{f"joint_{m}": joint[m] for m in MAPS},
                        groups=groups, gids=np.array(gids), codes=codes)
    print(f"wrote {out}")
    return out


def load(cfg):
    p = cache_dir(cfg) / "figures_cache.npz"
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run 08_figures.py without --reuse")
    return dict(np.load(p, allow_pickle=False))
