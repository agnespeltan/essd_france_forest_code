"""q of the published biomass map: one q per ~1 km block of GAMI cells (step 04).

Reference pixels as in step 03 (forest, AGB > 0, no disturbance since 1985) in the reference cells: interior
GAMI cells (not next to a GAMI hole) with GAMI age ≥ ref_min_age, no upper cap. Ratio of a pixel:
AGB_i / S50_i(A_c + Δ_G) (S50 blended over its GRECO weights). Per block of native cells (blocks.sizes, finest
first: ~1 km = 10 × 15 cells, then ~5 km = 50 × 75): median ratio over the block's reference pixels, if the
block has ≥ blocks.min_cells reference cells; else the next coarser block; else the national median.
ln q is interpolated bilinearly between the centres of the finest blocks onto the native grid (no per-cell q).

Output in the biomass folder (products.biomass, Age_map_biomass): gami_q_blocks.tif (native grid, band 1 = q, read by
step 05) and gami_q_blocks_report.txt. The per-cell alternative (sensitivity map biomass_qcell) is lib/gami_q/shrink.py.
"""

from __future__ import annotations

import numpy as np
import rasterio
from scipy.ndimage import map_coordinates
from tqdm import tqdm

from lib import products
from lib.curves import delta_g_lut
from lib.gami_q.common import Grid, Inputs, curves, read_native, settings
from lib.gami_q.native import cell_medians

KEY = 1 << 20  # block key = block row · KEY + block col


def block_settings(cfg):
    s = dict(sizes=[[10, 15], [50, 75]], min_cells=5)
    s.update((cfg.get("gami_q") or {}).get("blocks") or {})
    return s


def reference_ratios(cfg, grid, rows=600):
    """Absolute native (row, col) of each reference pixel's cell and its ratio AGB / S50(A_c + Δ_G)."""
    st = settings(cfg)
    inp = Inputs(cfg)
    cv = curves(cfg, inp.gids)
    dg = delta_g_lut(cfg)
    age, valid, edge, _, _, _ = read_native(cfg, grid)
    Ag = age.ravel().astype(np.float64)
    ref_cell = (valid & ~edge & (age >= float(st["ref_min_age"]))).ravel()
    cells, ratios = [], []
    for r in tqdm(range(0, grid.H, rows), desc="reference ratios"):
        h = min(rows, grid.H - r)
        iy, ix, code, y, wp, _, dist = inp.forest(grid.strip(r, h), with_dist=True)
        cl = grid.cells(r, iy, ix)
        k = cl >= 0
        k[k] = ref_cell[cl[k]]
        k &= (y > 0) & (y < 1e4) & (dist == 0)
        if not k.any():
            continue
        sv, _ = cv.pixels(code[k], wp[:, k]).stock(np.maximum(Ag[cl[k]] + dg[code[k]], 0.0))
        ok = np.isfinite(sv) & (sv > 0)
        cells.append(cl[k][ok])
        ratios.append((y[k][ok] / sv[ok]).astype(np.float32))
    inp.close()
    cell = np.concatenate(cells) if cells else np.zeros(0, np.int64)
    ratio = np.concatenate(ratios) if ratios else np.zeros(0, np.float32)
    return cell // grid.nc + grid.R0, cell % grid.nc + grid.C0, cell, ratio


def block_lnq(cr, cc, cell, ratio, sizes, min_cells, r0, c0, nr, nc):
    """ln q at the centres of the finest blocks covering native rows r0..r0+nr, cols c0..c0+nc (absolute), the
    level used (1.. finest first, len(sizes) + 1 = national) and the finest block size."""
    nat = float(np.median(ratio))
    br, bc = sizes[0]
    rb0, cb0 = r0 // br, c0 // bc
    nbr, nbc = (r0 + nr - 1) // br - rb0 + 1, (c0 + nc - 1) // bc - cb0 + 1
    lq = np.full((nbr, nbc), np.nan)
    lev = np.zeros((nbr, nbc), np.uint8)
    RR, CC = np.meshgrid(np.arange(nbr) + rb0, np.arange(nbc) + cb0, indexing="ij")
    for li, (sr, sc) in enumerate(sizes, 1):
        key = (cr // sr) * KEY + cc // sc
        u, med, _ = cell_medians(key, ratio)
        bc_, ncell = np.unique(np.unique((key.astype(np.int64) << 32) | cell) >> 32, return_counts=True)
        good = np.isin(u, bc_[ncell >= min_cells])
        u, lmed = u[good], np.log(med[good])
        ck = ((RR * br + br // 2) // sr) * KEY + (CC * bc + bc // 2) // sc  # coarse block of each fine centre
        i = np.minimum(np.searchsorted(u, ck), max(len(u) - 1, 0))
        hit = np.isnan(lq) & (len(u) > 0) & (u[i] == ck if len(u) else False)
        lq[hit], lev[hit] = lmed[i[hit]], li
    miss = np.isnan(lq)
    lev[miss], lq[miss] = len(sizes) + 1, np.log(nat)
    return lq, lev, (br, bc, rb0, cb0), nat


def interpolate(lq, geo, r0, c0, nr, nc, rows=500):
    """q on native rows r0..r0+nr, cols c0..c0+nc: bilinear ln q between block centres (edge: nearest)."""
    br, bc, rb0, cb0 = geo
    q = np.empty((nr, nc), np.float32)
    fc = (np.arange(nc) + c0 + 0.5) / bc - 0.5 - cb0
    for s in range(0, nr, rows):
        rr = np.arange(s, min(s + rows, nr))
        fr = (rr + r0 + 0.5) / br - 0.5 - rb0
        FR, FC = np.meshgrid(fr, fc, indexing="ij")
        q[rr] = np.exp(map_coordinates(lq, [FR.ravel(), FC.ravel()], order=1, mode="nearest")).reshape(len(rr), nc)
    return q


def build(cfg, window=None):
    b = block_settings(cfg)
    sizes = [tuple(x) for x in b["sizes"]]
    grid = Grid(cfg, window)
    d = products.folder(cfg, "biomass", window)
    cr, cc, cell, ratio = reference_ratios(cfg, grid)
    lq, lev, geo, nat = block_lnq(cr, cc, cell, ratio, sizes, int(b["min_cells"]), grid.R0, grid.C0, grid.nr, grid.nc)
    q = interpolate(lq, geo, grid.R0, grid.C0, grid.nr, grid.nc)
    with rasterio.open(products.native_path(cfg, window)) as s:
        prof = s.profile.copy()
    prof.update(count=1, dtype="float32", nodata=None)
    with rasterio.open(products.q_source_path(cfg, "biomass", window), "w", **prof) as o:
        o.write(q, 1)
        o.descriptions = ("q",)
        o.update_tags(method="median pixel ratio per block, bilinear between finest block centres",
                      sizes=str(sizes), min_cells=str(b["min_cells"]))
    names = [f"{r}×{c} cells" for r, c in sizes] + ["national"]
    br, bc, rb0, cb0 = geo
    lev_px = lev[cr // br - rb0, cc // bc - cb0]  # level of each reference pixel's finest block
    txt = (f"q per block (step 04): {len(ratio):,} reference pixels in {len(np.unique(cell)):,} cells; national "
           f"median ratio {nat:.3f}.\nLevel of the finest block, share of reference pixels: "
           + ", ".join(f"{n} {np.mean(lev_px == k):.1%}" for k, n in enumerate(names, 1))
           + "\n(share of all finest blocks of the native rectangle, sea and GAMI forest outside France included: "
           + ", ".join(f"{n} {np.mean(lev == k):.1%}" for k, n in enumerate(names, 1)) + ")"
           + "\nq P10 / P50 / P90 on the native grid: "
           + " / ".join(f"{np.percentile(q, p):.2f}" for p in (10, 50, 90)))
    (d / "gami_q_blocks_report.txt").write_text(txt)
    print(txt)
