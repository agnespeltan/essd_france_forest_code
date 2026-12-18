"""30 m age of the curve-inversion maps from q and the 30 m AGB (step 05): biomass (published), biomass_qcell and biomass_q1 (sensitivity).

Pixel i in native cell c: S_i = P50 curve a(1 − e^(−bt))^c + d·t of its TFV (d = 0 for plain CR) blended
over its GRECO weights as in the bookkeeping
(lib/gami_q/blend.py), on the bookkeeping's integer tables (kg/ha, ages 0..max_age). The age is the
largest integer t with q_c · S_i(t) ≤ AGB_i (kg/ha) — the bookkeeping's age-from-AGB rule, so
S(age) ≤ AGB / q < S(age + 1). AGB = 0 → age 0. No cap.
Plateau clamp from the relative AGB-map error ε (gami_q.agb_rel_error, default 0.30, the same as the std): on the curve
  σ_t / t = ε · S / (t · dS/dt);
t_max is the last integer age before σ_t / t first exceeds 1 on the blend of the clamp curves (P50 a, b and the
median c of the bootstrap draws; best fit if none); pixels with a larger age get t_max (a lower bound,
flag 2). ε = 0 → no clamp. Ages beyond the stratum's age_max_supported (oldest age in the fit data, blended over
the GRECO weights) are kept, extrapolated, and flagged (64). Gap cells (no GAMI age) use the q of their
location (block interpolation for biomass, local median for biomass_qcell).
q per map: biomass the ~1 km block q (step 04, gami_q_blocks.tif), biomass_qcell the shrunk per-cell q (step s1,
gami_q_shrunk.tif), biomass_q1 q = 1 (pure curve inversion, no q file; the GAMI ages of step 03 are used only for the
report's cell check and the gap flag).
q is stored at 30 m as int32 q · 1000 (forest_age_<map>_q_30m.tif, the value of the pixel's native cell); the
ages are built with that stored q (q = q_int / 1000, float64), so the bookkeeping reading q_int / 1000 sees the
same q. Outputs (lib/products.py): forest_age_<map>_30m.tif, _flags_30m.tif, [_q_30m.tif], _report.txt,
_hist10.csv in the map's folder.
"""

from __future__ import annotations

import uuid
from contextlib import ExitStack

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

from lib import products
from lib.gami_q.common import HIST_LABELS, NB, ND, Grid, Inputs, age_classes, curves, hist10, settings

Q_SCALE = 1000  # the 30 m q raster holds round(q · Q_SCALE) as int32
FL_GAP, FL_CLAMP, FL_ABOVE, FL_NO, FL_ZERO, FL_FALLBACK, FL_BEYOND = 1, 2, 4, 8, 16, 32, 64
FLAGS = {FL_GAP: "gap cell", FL_CLAMP: "clamped (age > t_max)", FL_ABOVE: "AGB ≥ q · asymptote",
         FL_NO: "no AGB / no q", FL_ZERO: "AGB = 0", FL_FALLBACK: "fallback TFV curve",
         FL_BEYOND: "age > age_max_supported (extrapolated)"}


def ages(px, agb, q):
    """Integer age, clamp flag and above-asymptote flag for blended pixels ``px``.

    agb in Mg/ha (NaN = none), q > 0 (NaN = none). Age −1 where agb / q / curve is missing.
    """
    ok = px.ok & np.isfinite(agb) & np.isfinite(q) & (q > 0)
    y = np.where(ok, np.round(agb * 1000.0), 0.0)
    qq = np.where(ok, q, 1.0)
    t = px.age_floor(y, qq)
    tmax = px.age_clamp()
    clamped = ok & (t > tmax)
    above = ok & (y >= qq * 1000.0 * px.asymptote())
    return np.where(ok, np.minimum(t, tmax), -1), clamped, above


def stored_q(q):
    """round(q · Q_SCALE) as int32 (≥ 1, so a tiny q stays positive); ND where q is NaN or ≤ 0."""
    ok = np.isfinite(q) & (q > 0)
    return np.where(ok, np.maximum(np.round(np.where(ok, q, 0) * Q_SCALE), 1), ND).astype(np.int32)


def _cell_sum(acc, cl, v):
    """acc[cl] += v (bincount over the strip's cell range, exact for integer v)."""
    if len(cl):
        lo = cl.min()
        n = cl.max() - lo + 1
        acc[lo:lo + n] += np.bincount(cl - lo, weights=v, minlength=n)


def build(cfg, window=None, rows=600, key="biomass"):
    """Step 05: age of the inversion map ``key`` (biomass, biomass_qcell or biomass_q1); biomass / biomass_qcell also write their 30 m q."""
    if key not in products.INVERSIONS:
        raise ValueError(f"{key} is not a curve-inversion map ({', '.join(products.INVERSIONS)})")
    q_one = key == "biomass_q1"
    s = settings(cfg)
    eps = float(s["agb_rel_error"])
    grid = Grid(cfg, window)
    with rasterio.open(products.native_path(cfg, window)) as f:
        Af = f.read(2).ravel()
    if q_one:
        qi = np.full(grid.nr * grid.nc, Q_SCALE, np.int32)
    else:
        qsrc = products.q_source_path(cfg, key, window)
        with rasterio.open(qsrc) as f:
            assert (f.height, f.width) == (grid.nr, grid.nc), f"{qsrc.name} does not match the native sub-grid"
            qi = stored_q(f.read(1).ravel())
    d = products.folder(cfg, key, window)
    age_name, q_name = products.name(key), products.name(key, "q")
    qf = np.where(qi > 0, qi / Q_SCALE, np.nan)
    inp = Inputs(cfg)
    cv = curves(cfg, inp.gids)
    prof = grid.profile30()
    run_id = uuid.uuid4().hex
    with ExitStack() as stack:
        oa = stack.enter_context(rasterio.open(d / age_name, "w", **prof))
        of = stack.enter_context(rasterio.open(d / products.name(key, "flags"), "w",
                                               **grid.profile30("uint8", 255, predictor=1)))
        if q_one:
            oq = None
            oa.update_tags(q="1 (pure inversion of the P50 net accumulation curve)", run_id=run_id)
        else:
            oq = stack.enter_context(rasterio.open(d / q_name, "w", **dict(prof, dtype="int32")))
            oa.update_tags(q_map=q_name, run_id=run_id)
            oq.update_tags(q_scale=str(Q_SCALE), run_id=run_id, age_map=age_name)
            oq.update_tags(1, scale=str(1 / Q_SCALE))
        oa.update_tags(agb_rel_error=str(eps))
        csum, ccnt = np.zeros(len(qf)), np.zeros(len(qf))
        hist, flc = np.zeros(NB), np.zeros(256)
        for r in tqdm(range(0, grid.H, rows), desc="30 m age"):
            h = min(rows, grid.H - r)
            win = Window(0, r, grid.W, h)
            age_b = np.full((h, grid.W), ND, np.int16)
            fl_b = np.full((h, grid.W), 255, np.uint8)
            q_b = np.full((h, grid.W), ND, np.int32)
            iy, ix, code, y, wp, _ = inp.forest(grid.strip(r, h))
            if len(iy):
                cl = grid.cells(r, iy, ix)
                inside, c0 = cl >= 0, np.maximum(cl, 0)
                q = np.where(inside, qf[c0], np.nan)
                gap = ~np.isfinite(np.where(inside, Af[c0], np.nan))
                y[(y < 0) | (y > 1e4)] = np.nan
                px = cv.pixels(code, wp)
                t, clamped, above = ages(px, y, q)
                ok = t >= 0
                beyond = ok & (t > px.age_max())
                fl = (gap * FL_GAP | clamped * FL_CLAMP | above * FL_ABOVE | ~ok * FL_NO | (ok & (y == 0)) * FL_ZERO
                      | px.fallback * FL_FALLBACK | beyond * FL_BEYOND).astype(np.uint8)
                ti = np.where(ok, t, ND).astype(np.int16)
                age_b[iy, ix] = ti
                q_b[iy, ix] = np.where(inside, qi[c0], ND)
                fl_b[iy, ix] = fl
                flc += np.bincount(fl, minlength=256)
                hist += hist10(ti[ok])
                m = ok & inside & ~gap
                _cell_sum(csum, cl[m], t[m])
                _cell_sum(ccnt, cl[m], np.ones(m.sum()))
            oa.write(age_b, 1, window=win)
            of.write(fl_b, 1, window=win)
            if oq is not None:
                oq.write(q_b, 1, window=win)
    inp.close()
    head = {"biomass_q1": "q = 1 (pure inversion of the P50 curve). ", "biomass_qcell": "q = shrunk GAMI q per cell (step s1). ",
            "biomass": "q = GAMI q per ~1 km block (step 04). "}[key]
    report(d, key, f"{key}: " + head, eps, flc, hist, csum, ccnt, Af)


def report(d, key, head, eps, flc, hist, csum, ccnt, Af):
    tot = flc.sum()
    share = {n: flc[[k for k in range(256) if k & b]].sum() / tot for b, n in FLAGS.items()}
    hs = pd.Series(hist / hist.sum() * 100, index=HIST_LABELS)
    m = ccnt > 0
    dif = csum[m] / ccnt[m] - Af[m]
    wts = ccnt[m]
    o = np.argsort(dif)
    cw = np.cumsum(wts[o]) / wts.sum()
    pct = {k: dif[o][np.searchsorted(cw, k)] for k in (0.05, 0.25, 0.5, 0.75, 0.95)}
    clamp = (f"[clamp from AGB error ε = {eps}; t_max on the blend of bootstrap-median-c curves]\n"
             if eps > 0 else "[no clamp]\n")
    txt = (clamp + head + "30 m age from q and AGB (largest integer age with q_c · S50(age) ≤ AGB; S50 blended "
           "over the GRECO weights as in the bookkeeping).\n\n"
           "Flag shares (forest pixels): " + ", ".join(f"{k} {v:.1%}" for k, v in share.items())
           + "\n\nAge classes (% of forest pixels with an age):\n" + age_classes(hs).round(1).to_string()
           + f"\n≥ 200 yr {hs.iloc[20:].sum():.1f} %, 300+ {hs.iloc[-1]:.1f} %"
           + "\n\nCell check (GAMI cells): mean 30 m age − GAMI age, pixel-weighted percentiles: "
           + ", ".join(f"P{int(k * 100)} {v:+.1f}" for k, v in pct.items())
           + f"; mean {np.average(dif, weights=wts):+.1f} yr; |diff| ≤ 10 yr in "
           + f"{np.sum(wts[np.abs(dif) <= 10]) / wts.sum():.1%} of pixels.")
    (d / products.name(key, "report", "txt")).write_text(txt)
    hs.to_csv(d / products.name(key, "hist10", "csv"), header=["share_%"])
    print(txt)
