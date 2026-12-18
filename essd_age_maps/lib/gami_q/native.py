"""Raw site factor q on the GAMI native grid (step 03).

Per native cell c with a GAMI age A_c:  q_c = median_i AGB_i / S50_i(A_ic)
over the cell's reference pixels i: 30 m forest pixels with AGB > 0 and no detected disturbance since 1985
(latest disturbance year = 0). The median of the pixel ratios makes the median 30 m age of the cell's
reference pixels equal to A_c in step 05 (exact for a single curve, since the inversion is monotone in AGB),
whereas the ratio of sums ΣAGB / ΣS50 (band q_sum_ratio, kept for comparison) only matches the cell's
biomass and lets a few high-AGB pixels make the others read young. S50_i is the P50 net accumulation curve of the
pixel's TFV blended over its GRECO weights as in the bookkeeping (lib/gami_q/blend.py), and
A_ic = max(A_c + Δ_G(TFV_i), 0) is the GAMI age on the curves' age axis (the curves were fitted on GAMI ages
shifted by Δ_G, column delta_G of the curves CSV; same shift as the species_corrected_gami sensitivity map, step 02).
No clip, no shrinkage; cells without a GAMI age stay NaN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from tqdm import tqdm

from lib.curves import TFV_CONIFER, delta_g_lut
from lib import products
from lib.gami_q.common import Grid, Inputs, curves, read_native, weighted_quantiles

BANDS = ("q", "gami_age", "agb_mean", "s50_mean", "n_agb_px", "n_forest_px", "edge", "dlnS50_dt", "n_ref_px",
         "q_sum_ratio")
AGE_CLS = ["0-19", "20-39", "40-59", "60-99", "100+"]


def _reduce(parts):
    """Sum per-strip (cell, values…) records over cells."""
    cell = np.concatenate([p[0] for p in parts])
    vals = np.concatenate([p[1] for p in parts], axis=1)
    u, inv = np.unique(cell, return_inverse=True)
    return u, np.stack([np.bincount(inv, weights=v, minlength=len(u)) for v in vals])


def cell_medians(cell, ratio):
    """Median of ratio (> 0) per cell, in one sort: key = cell << 32 | float32 bits (monotone for x > 0).
    Returns (cells, median, n); even n → mean of the two middle values."""
    key = (cell.astype(np.int64) << 32) | np.asarray(ratio, np.float32).view(np.uint32).astype(np.int64)
    key.sort()
    c = key >> 32
    v = (key & 0xFFFFFFFF).astype(np.uint32).view(np.float32)
    start = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    n = np.diff(np.r_[start, len(key)])
    med = 0.5 * (v[start + (n - 1) // 2].astype(np.float64) + v[start + n // 2])
    return c[start], med, n


def build(cfg, window=None, rows=600):
    d = products.folder(cfg, "biomass", window)
    grid = Grid(cfg, window)
    inp = Inputs(cfg)
    cv = curves(cfg, inp.gids)
    dg = delta_g_lut(cfg)
    age, valid, edge, gprof, gtr, _ = read_native(cfg, grid)
    Ag = age.ravel().astype(np.float64)
    Vg = valid.ravel()
    del age
    print(f"native sub-grid rows {grid.R0}+{grid.nr}, cols {grid.C0}+{grid.nc}")

    parts, ref_cell, ref_ratio = [], [], []
    for r in tqdm(range(0, grid.H, rows), desc="q native"):
        h = min(rows, grid.H - r)
        w = grid.strip(r, h)
        iy, ix, code, y, wp, _, dist = inp.forest(w, with_dist=True)
        if not len(iy):
            continue
        cl = grid.cells(r, iy, ix)
        k = cl >= 0
        code, y, cl, wp, dist = code[k], y[k], cl[k], wp[:, k], dist[k]
        good = (y >= 0) & (y < 1e4) & Vg[cl]
        px = cv.pixels(code, wp)
        sv, dv = px.stock(np.maximum(Ag[cl] + dg[code], 0.0))
        m = good & np.isfinite(sv) & np.isfinite(dv)
        ref = m & (y > 0) & (dist == 0) & (sv > 0)
        ref_cell.append(cl[ref])
        ref_ratio.append((y[ref] / sv[ref]).astype(np.float32))
        z = np.where(m, 1.0, 0.0)
        parts.append(_reduce([(cl, np.stack([np.ones(len(cl)), z, z * np.nan_to_num(y), z * np.nan_to_num(sv),
                                             z * np.nan_to_num(dv), z * np.isin(code, sorted(TFV_CONIFER))]))]))
    inp.close()
    cell, (nf, n, sy, ss, sd, ncon) = _reduce(parts)
    del parts
    rc, rmed, rn = cell_medians(np.concatenate(ref_cell), np.concatenate(ref_ratio))
    del ref_cell, ref_ratio
    j = np.searchsorted(rc, cell)
    hit = (j < len(rc)) & (rc[np.minimum(j, len(rc) - 1)] == cell)
    q = np.where(hit, rmed[np.minimum(j, len(rc) - 1)], np.nan)
    nref = np.where(hit, rn[np.minimum(j, len(rc) - 1)], 0).astype(float)
    with np.errstate(all="ignore"):
        q_sum = np.where((n > 0) & (ss > 0), sy / ss, np.nan)
        agb = np.where(n > 0, sy / n, np.nan)
        smean = np.where(n > 0, ss / n, np.nan)
        dln = np.where((n > 0) & (ss > 0), sd / ss, np.nan)  # d ln S50 / dt at A_c (pixel mix), 1/yr
    Vf = Vg[cell]
    Af = np.where(Vf, Ag[cell], np.nan)
    Ef = edge.ravel()[cell]
    bands = [q, Af, agb, smean, n, nf, Ef.astype(float), dln, nref, q_sum]
    prof = dict(gprof, driver="GTiff", width=grid.nc, height=grid.nr, transform=gtr, count=len(bands),
                dtype="float32", nodata=np.nan, compress="deflate", predictor=3, tiled=True, blockxsize=256,
                blockysize=256, BIGTIFF="IF_SAFER", num_threads="ALL_CPUS")
    with rasterio.open(d / products.NATIVE, "w", **prof) as o:
        for j, v in enumerate(bands, 1):
            full = np.full(grid.nr * grid.nc, np.nan, np.float32)
            full[cell] = v
            o.write(full.reshape(grid.nr, grid.nc), j)
        o.descriptions = BANDS
    report(d, q, Af, agb, smean, nref, Ef, np.where(n > 0, ncon / np.maximum(n, 1), np.nan), q_sum)


def report(d, q, A, agb, s, n, edge, con, q_sum):
    t = pd.DataFrame(dict(q=q, A=A, agb=agb, s=s, n=n, edge=edge, con=con, qs=q_sum))
    t = t[np.isfinite(t.q)]
    t["age"] = pd.cut(t.A, [0, 20, 40, 60, 100, 1000], right=False, labels=AGE_CLS)
    qs = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
    rows = []
    for name, x in [("all", t), ("interior", t[~t.edge]), ("edge", t[t.edge]),
                    ("broadleaf (con < 0.5)", t[t.con < 0.5]), ("conifer (con ≥ 0.5)", t[t.con >= 0.5])] + \
                   [(f"age {c}", t[t.age == c]) for c in AGE_CLS]:
        if not len(x):
            continue
        v = weighted_quantiles(x.q.to_numpy(), x.n.to_numpy(), qs)
        lq = np.log(x.q.clip(lower=1e-3))
        rows.append(dict(group=name, kha=x.n.sum() * 0.09 / 1e3, **{f"P{int(p * 100)}": vv for p, vv in zip(qs, v)},
                         sd_lnq=np.sqrt(np.cov(lq, aweights=x.n)) if len(x) > 1 else np.nan,
                         share_q_lt_0_3=(x.n * (x.q < 0.3)).sum() / x.n.sum(),
                         share_q_gt_2_5=(x.n * (x.q > 2.5)).sum() / x.n.sum(),
                         share_q_gt_5=(x.n * (x.q > 5)).sum() / x.n.sum()))
    rep = pd.DataFrame(rows).set_index("group")
    pd.set_option("display.width", 250)
    ok = np.isfinite(t.qs) & (t.qs > 0) & (t.q > 0)
    lr = np.log(t.q[ok] / t.qs[ok])
    txt = (f"Raw q = median_i AGB_i / S50_i(A_c) per GAMI native cell over reference pixels (AGB > 0, no disturbance "
           f"since 1985), no constraint. {len(t):,} cells, {t.n.sum() * 0.09 / 1e3:,.0f} kha of reference forest. "
           f"Quantiles weighted by reference pixels.\nMedian ratio / ratio of sums (old q): median "
           f"{np.exp(np.median(lr)):.3f}, P10 {np.exp(np.quantile(lr, 0.1)):.3f}, P90 {np.exp(np.quantile(lr, 0.9)):.3f}."
           f"\n\n" + rep.round(3).to_string())
    (d / "gami_q_native_report.txt").write_text(txt)
    rep.to_csv(d / "gami_q_native_report.csv")
    print(txt)
