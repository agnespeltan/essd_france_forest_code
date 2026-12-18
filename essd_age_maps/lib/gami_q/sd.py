"""Age std of the curve-inversion maps (step 06): biomass (published; GAMI q per ~1 km block), biomass_qcell (per-cell q) and biomass_q1 (q = 1).

σ = √(σ_curve² + σ_AGB²), int16 years, for every pixel with an age in the step 05 map.

σ_curve  bootstrap of the net accumulation curves that also redraws Δ_G (gami_q.sd_bootstrap_csv, the ``_dG``
         draws of essd_growth_curves: each draw k refits the curve with the GAMI ages shifted by its own Δ_G
         offset off_k; draws looked up under the curve's boot_source). Draw curve:
         S_k(t) = a_50,k (1 − e^(−b_k t))^c_k + d_50,k t. σ = (P84 − P16) / 2 of the draw ages t_k (= σ for a
         normal spread, robust to skew). Draws that never reach the target give t_k = ∞; if P84 is ∞ the upper
         side is open (flag 2) and σ_curve = t0 − P16.
         biomass_q1: t_k = S_k⁻¹(S50(t0)).
         biomass / biomass_qcell: the age sits where AGB / q = S50(t0), with q anchored on the cell's GAMI age A* = A_c + Δ_G
         (step 03). Redoing that with draw k (anchor A* + off_k, q_k = q · S50(A*) / S_k(A* + off_k)) gives
         t_k = S_k⁻¹(S50(t0) · S_k(A* + off_k) / S50(A*)): the curve's level cancels against the anchor and
         only its shape and Δ_G remain. The anchor uses max(A_c, ref_min_age), because q comes from the
         reference cells (GAMI age ≥ ref_min_age): the 1 km blocks use only these cells, and the per-cell q of
         biomass_qcell pulls younger cells to their local median; at a near-zero anchor S50(A*) → 0 would also blow the
         ratio up. Tabulated per curve × anchor × t0 (0..ANCHOR_MAX yr, larger values clipped). With 1 km block q the anchor is the pixel's own cell (approximation: the block median
         mixes cells). Gap cells (no GAMI age) take the biomass_q1 term.
         A pixel blending several GRECO layers takes Σ_g w_g σ_g. Curves without draws: σ_curve = 0 (flag 4).
σ_AGB    relative AGB-map error ε_sd (gami_q.agb_rel_sd, 0.30: MAE 60 Mg/ha on a reference mean of 250 Mg/ha,
         ×1.25 for a normal error). The pixel's AGB / q sits at S(t0) on its curve, so the ages t± at
         S(t0)·(1 ± ε_sd) depend only on the curve and t0 (and not on q): σ_AGB(t0) = (t+ − t−) / 2, tabulated
         per curve like σ_curve. Where t+ passes the curve's plateau clamp t_max (or the oldest tabulated age)
         the upper side is open (flag 1) and t+ = t_max. Mixed pixels: Σ_g w_g σ_g(t0), open if any layer is.

Both terms are tables (curve × integer age), so the per-pixel work is a gather: no age search.

Flags (uint8): 1 AGB upper side open, 2 curve upper side open, 4 no bootstrap draws, 255 no age.
"""

from __future__ import annotations

from contextlib import ExitStack

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from tqdm import tqdm

from lib import products
from lib.config import output_dir, resolve_under
from lib.curves import curves_df, delta_g_lut
from lib.gami_q.blend import _cr
from lib.gami_q.common import ND, Grid, Inputs, curves, settings

FL_AGB_OPEN, FL_CURVE_OPEN, FL_NO_DRAWS = 1, 2, 4
Q_LO, Q_HI = 0.16, 0.84
STEP = 0.25  # yr, resolution of the draw inversion
AGE_EDGES = [0, 10, 20, 30, 40, 60, 80, 100, 150]
NBIN = 301  # σ histogram bins (yr, last = ≥ 300)
ANCHOR_MAX = 300  # biomass_qcell table: anchors and ages 0..ANCHOR_MAX yr


def sd_bootstrap_path(cfg):
    s = settings(cfg)
    return resolve_under(output_dir(cfg), s.get("sd_bootstrap_csv", "net_accumulation_curves_agb_greco_simple_bootstrap_dG.csv"))


def draw_params(cfg, gids, cv):
    """Bootstrap draws (a_50, b, c, d_50, Δ_G offset) per flat curve index of ``cv``: array (5, n curves, K);
    NaN where none (offset 0 when the file has no dG_offset)."""
    boot = pd.read_csv(sd_bootstrap_path(cfg), dtype={"TFV": str, "greco": str})
    boot = boot[boot.ok.astype(bool)]
    src = {(r.TFV, r.greco): str(r.boot_source) for r in curves_df(cfg).itertuples()}
    groups = dict(tuple(boot.groupby(["TFV", "greco"])))
    K = max((len(g) for g in groups.values()), default=0)
    P = np.full((5, len(cv.a), max(K, 1)), np.nan)
    for ci, code in enumerate(cv.codes):
        for gi, g in enumerate(gids):
            if not cv.have[ci, gi]:
                continue
            key = (str(code), g)
            grp = groups.get((key[0], src.get(key, g)), groups.get(key))
            if grp is None:
                continue
            d = grp["d_50"].to_numpy(float) if "d_50" in grp else np.zeros(len(grp))
            f = ci * cv.n_greco + gi
            off = grp["dG_offset"].to_numpy(float) if "dG_offset" in grp else np.zeros(len(grp))
            P[:, f, :len(grp)] = (grp["a_50"], grp["b"], grp["c"], np.nan_to_num(d, nan=0.0), np.nan_to_num(off))
    return P


def curve_sd_table(cv, P, max_age=None):
    """σ_curve (yr) per flat curve and integer age 0..max_age: array (n curves, n ages); NaN = no draws.
    Also the open-upper-side mask (P84 of the draw ages is ∞)."""
    n_t = (cv.max_age if max_age is None else int(max_age)) + 1
    t0 = np.arange(n_t, dtype=np.float64)
    tg = np.arange(0.0, n_t - 1 + STEP, STEP)
    out = np.full((len(cv.a), n_t), np.nan)
    open_ = np.zeros((len(cv.a), n_t), bool)
    for f in range(len(cv.a)):
        a, b, c, d = P[:4, f, :]
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        if not ok.any():
            continue
        y = _cr(t0, cv.a[f], cv.b[f], cv.c[f], cv.d[f])
        with np.errstate(all="ignore"):
            S = _cr(tg[None, :], a[ok, None], b[ok, None], c[ok, None], d[ok, None])
        S = np.maximum.accumulate(np.nan_to_num(S, nan=0.0), axis=1)  # non-decreasing (guards rounding)
        idx = np.stack([np.searchsorted(s, y, side="left") for s in S])
        out[f], open_[f] = _spread(np.where(idx < len(tg), tg[np.minimum(idx, len(tg) - 1)], np.inf), t0)
    return np.maximum(out, 0.0), open_


def _spread(tk, t0):
    """(P84 − P16) / 2 over axis 0 of the draw ages tk (∞ = never reached) and the open mask (P84 = ∞);
    open: t0 − P16 (0 if P16 is ∞ too)."""
    k = len(tk)
    il, ih = int(np.floor(Q_LO * (k - 1))), int(np.ceil(Q_HI * (k - 1)))
    part = np.partition(tk, (il, ih), axis=0)
    lo, hi = part[il], part[ih]
    op = ~np.isfinite(hi)
    with np.errstate(invalid="ignore"):
        return np.where(op, np.where(np.isfinite(lo), t0 - lo, 0.0), (hi - lo) / 2.0), op


def anchored_sd_table(cv, P, n=ANCHOR_MAX + 1):
    """biomass_qcell σ_curve per flat curve × anchor A* (0..n−1) × age t0 (0..n−1), float32 (NaN = no draws), and the open
    mask: t_k = S_k⁻¹(S50(t0) · S_k(A* + off_k) / S50(A*)) over the draws k."""
    A = np.arange(n, dtype=np.float64)
    t0 = np.arange(n, dtype=np.float64)
    tg = np.arange(0.0, cv.max_age + STEP, STEP)
    out = np.full((len(cv.a), n, n), np.nan, np.float32)
    open_ = np.zeros((len(cv.a), n, n), bool)
    for f in range(len(cv.a)):
        a, b, c, d, off = P[:, f, :]
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
        if not ok.any():
            continue
        a, b, c, d, off = (x[ok, None] for x in (a, b, c, d, off))
        y0 = _cr(t0, cv.a[f], cv.b[f], cv.c[f], cv.d[f])
        s50 = _cr(A, cv.a[f], cv.b[f], cv.c[f], cv.d[f])
        s50[0] = s50[1]  # anchor at age 0: S50 = 0, take the 1-yr ratio
        with np.errstate(all="ignore"):
            S = np.maximum.accumulate(np.nan_to_num(_cr(tg[None, :], a, b, c, d), nan=0.0), axis=1)
            SA = _cr(np.maximum(A[None, :] + off, 0.0), a, b, c, d)
            SA[:, 0] = _cr(np.maximum(1.0 + off[:, 0], 0.0), a[:, 0], b[:, 0], c[:, 0], d[:, 0])
            rho = np.where(s50 > 0, SA / s50, 1.0)  # (K, anchors)
        tk = np.empty((len(rho), n, n), np.float32)
        for k in range(len(rho)):
            idx = np.searchsorted(S[k], (rho[k][:, None] * y0[None, :]).ravel(), side="left")
            tk[k] = np.where(idx < len(tg), tg[np.minimum(idx, len(tg) - 1)], np.inf).reshape(n, n)
        out[f], open_[f] = _spread(tk, t0[None, :])
    return np.maximum(out, 0.0), open_


def agb_sd_table(cv, eps, max_age=None):
    """σ_AGB (yr) per flat curve and integer age t0: ages t± where the P50 curve reaches S(t0)·(1 ± eps);
    open where t+ > the curve's t_max or beyond the tabulated ages. Returns (σ, open), each (n curves, n ages)."""
    n_t = (cv.max_age if max_age is None else int(max_age)) + 1
    t0 = np.arange(n_t, dtype=np.float64)
    tg = np.arange(0.0, n_t - 1 + STEP, STEP)
    with np.errstate(all="ignore"):
        S = _cr(tg[None, :], cv.a[:, None], cv.b[:, None], cv.c[:, None], cv.d[:, None])
        y = _cr(t0[None, :], cv.a[:, None], cv.b[:, None], cv.c[:, None], cv.d[:, None])
    S = np.maximum.accumulate(np.nan_to_num(S, nan=0.0), axis=1)
    y = np.nan_to_num(y, nan=0.0)
    out = np.zeros((len(cv.a), n_t))
    open_ = np.zeros((len(cv.a), n_t), bool)
    for f in range(len(cv.a)):
        lo = tg[np.minimum(np.searchsorted(S[f], y[f] * (1.0 - eps), side="left"), len(tg) - 1)]
        ih = np.searchsorted(S[f], y[f] * (1.0 + eps), side="left")
        hi = tg[np.minimum(ih, len(tg) - 1)]
        tmax = float(cv.tmax[f])
        open_[f] = (ih >= len(tg)) | (hi > tmax)
        out[f] = (np.minimum(hi, tmax) - np.minimum(lo, tmax)) / 2.0
    return np.maximum(out, 0.0), open_


def pixel_sd(px, tab, open_tab, t0, anchor=None):
    """Σ_g w_g σ_g over the pixel's GRECO layers (table gather at t0, and at the anchor for a 3-D biomass_qcell table), the
    open mask (any layer with weight > 0 open) and the no-value mask (a layer with weight > 0 has NaN: no
    draws; σ there = 0)."""
    n_t = tab.shape[-1]
    t = np.clip(t0, 0, n_t - 1)[:, None]
    if tab.ndim == 3:
        idx = (px.fi * tab.shape[1] + np.clip(anchor, 0, tab.shape[1] - 1)[:, None]) * n_t + t
    else:
        idx = px.fi * n_t + t
    w = px.wn
    sd = tab.ravel()[idx]
    nov = ((w > 0) & ~np.isfinite(sd)).any(1)
    s = (w * np.nan_to_num(sd, nan=0.0)).sum(1)
    op = ((w > 0) & open_tab.ravel()[idx]).any(1)
    return np.where(nov, 0.0, s), op & ~nov, nov


def build(cfg, window=None, rows=600, key="biomass"):
    """Step 06: std of the inversion map ``key`` (biomass, biomass_qcell or biomass_q1), next to its step 05 age raster."""
    if key not in products.INVERSIONS:
        raise ValueError(f"{key} is not a curve-inversion map ({', '.join(products.INVERSIONS)})")
    q_one = key == "biomass_q1"
    s = settings(cfg)
    eps = float(s.get("agb_rel_sd", 0.30))
    d = products.folder(cfg, key, window)
    grid = Grid(cfg, window)
    inp = Inputs(cfg)
    cv = curves(cfg, inp.gids)
    P = draw_params(cfg, inp.gids, cv)
    tab_c, open_c = curve_sd_table(cv, P)
    tab_a, open_a = agb_sd_table(cv, eps)
    if not q_one:
        print("biomass_qcell anchored bootstrap table …", flush=True)
        tab_h, open_h = anchored_sd_table(cv, P)
        with rasterio.open(products.native_path(cfg, window)) as f:
            Af = f.read(2).ravel()  # raw GAMI cell age (NaN: gap cell)
        dg = np.rint(delta_g_lut(cfg)).astype(np.int64)
        ref_min = float(s["ref_min_age"])
    prof = grid.profile30()
    n_cls = len(AGE_EDGES)
    st = dict(h_sd=np.zeros((n_cls, NBIN)), h_curve=np.zeros((n_cls, NBIN)), h_agb=np.zeros((n_cls, NBIN)),
              n=np.zeros(n_cls), flags=np.zeros(8))
    with ExitStack() as stack:
        age_src = stack.enter_context(rasterio.open(d / products.name(key)))
        osd = stack.enter_context(rasterio.open(d / products.name(key, "sd"), "w", **prof))
        ofl = stack.enter_context(rasterio.open(d / products.name(key, "sd_flags"), "w",
                                                **grid.profile30("uint8", 255, predictor=1)))
        osd.update_tags(method=__doc__.split("\n\n")[1].replace("\n", " "), agb_rel_sd=str(eps),
                        bootstrap=str(sd_bootstrap_path(cfg).name))
        for r in tqdm(range(0, grid.H, rows), desc="age std"):
            h = min(rows, grid.H - r)
            win = Window(0, r, grid.W, h)
            sd_b = np.full((h, grid.W), ND, np.int16)
            fl_b = np.full((h, grid.W), 255, np.uint8)
            iy, ix, code, y, wp, _ = inp.forest(grid.strip(r, h))
            if len(iy):
                t0 = age_src.read(1, window=win)[iy, ix].astype(np.int64)  # output grid (window origin)
                m = t0 != ND
                iy, ix, code, y, wp, t0 = iy[m], ix[m], code[m], y[m], wp[:, m], t0[m]
            if len(iy):
                y = np.where((y < 0) | (y > 1e4) | ~np.isfinite(y), 0.0, y)
                px = cv.pixels(code, wp)
                sc, oc, nod = pixel_sd(px, tab_c, open_c, t0)
                if not q_one:
                    cl = grid.cells(r, iy, ix)
                    a_c = np.where(cl >= 0, Af[np.maximum(cl, 0)], np.nan)
                    has = np.isfinite(a_c)
                    if has.any():
                        a_ref = np.maximum(np.rint(np.nan_to_num(a_c)), ref_min)  # q comes from cells ≥ ref_min_age
                        anc = np.maximum(a_ref + dg[code], 0).astype(np.int64)
                        sh, oh, nh = pixel_sd(px, tab_h, open_h, t0, anc)
                        sc, oc, nod = (np.where(has, x, z) for x, z in ((sh, sc), (oh, oc), (nh, nod)))
                sa, oa, _ = pixel_sd(px, tab_a, open_a, t0)
                sa = np.where(y > 0, sa, 0.0)  # AGB = 0: age 0 whatever the relative error
                oa &= y > 0
                sd = np.sqrt(sc ** 2 + sa ** 2)
                fl = (oa * FL_AGB_OPEN | oc * FL_CURVE_OPEN | nod * FL_NO_DRAWS).astype(np.uint8)
                sd_b[iy, ix] = np.minimum(np.rint(sd), 32000).astype(np.int16)
                fl_b[iy, ix] = fl
                cls = np.searchsorted(AGE_EDGES, t0, side="right") - 1
                for k, v in (("h_sd", sd), ("h_curve", sc), ("h_agb", sa)):
                    b = cls * NBIN + np.minimum(np.rint(v), NBIN - 1).astype(np.int64)
                    st[k] += np.bincount(b, minlength=n_cls * NBIN).reshape(n_cls, NBIN)
                st["n"] += np.bincount(cls, minlength=n_cls)
                st["flags"] += [((fl & b) > 0).sum() for b in (1, 2, 4, 8, 16, 32, 64, 128)]
            osd.write(sd_b, 1, window=win)
            ofl.write(fl_b, 1, window=win)
    inp.close()
    report(d, key, eps, st)


def _median(h):
    c = np.cumsum(h)
    return int(np.searchsorted(c, 0.5 * c[-1])) if c[-1] else np.nan


def report(d, key, eps, st):
    labels = [f"{lo}-{hi - 1}" for lo, hi in zip(AGE_EDGES[:-1], AGE_EDGES[1:])] + [f"{AGE_EDGES[-1]}+"]
    rows = []
    for k, lab in enumerate(labels):
        if st["n"][k]:
            rows.append({"age": lab, "% px": st["n"][k] / st["n"].sum() * 100,
                         "σ median": _median(st["h_sd"][k]), "σ_curve median": _median(st["h_curve"][k]),
                         "σ_AGB median": _median(st["h_agb"][k]),
                         "σ P90": int(np.searchsorted(np.cumsum(st["h_sd"][k]), 0.9 * st["h_sd"][k].sum()))})
    n = st["n"].sum()
    t = pd.DataFrame(rows)
    txt = [f"Age std of {key}: σ = √(σ_curve² + σ_AGB²), curve bootstrap and relative AGB error ε_sd = {eps:g}. "
           f"{n:,.0f} pixels with an age.",
           "\nBy age class (yr):\n" + t.round(1).to_string(index=False),
           f"\nFlags: AGB upper side open (plateau) {st['flags'][0] / n:.1%}; curve upper side open "
           f"{st['flags'][1] / n:.1%}; no bootstrap draws {st['flags'][2] / n:.2%}."]
    t.to_csv(d / products.name(key, "sd_report", "csv"), index=False)
    out = "\n".join(txt)
    (d / products.name(key, "sd_report", "txt")).write_text(out)
    print(out)
