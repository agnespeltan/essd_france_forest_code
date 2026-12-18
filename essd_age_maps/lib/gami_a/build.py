"""Step 02: GAMI age at 30 m, with GAMI gaps filled by AGB-matched donors (lib/gami_a/fill.py). One pass writes
the published stand-age map stand (products.stand folder) and the sensitivity maps stand_gami, species_corrected_gami and species_corrected_gami_known
(Age_map_sensitivity/gami).

stand_gami  age of the GAMI v3.1 native cell holding the pixel centre (raw GAMI, no resampling); in a GAMI gap, the
    donor fill.
species_corrected_gami  max(stand_gami + Δ_G(TFV), 0): Δ_G = shift aligning GAMI on stand-replacing EFDA ages, one value per TFV, from the
    net accumulation curves CSV (column delta_G). Clipped at 0 (flag 16).

Fill test: the interior GAMI cells of a fixed pseudo-random 5 % of 3 × 3-cell blocks (hash of the block id) are
held out, so that, as for a real gap behind its edge cells, the nearest donor is often more than one cell away:
never donors, filled as if they were gaps (donor fill and nearest donor cell) and compared with their own GAMI age (report).
Edge cells are not used as test units: GAMI ages next to a GAMI hole are about half the interior ages at the same
AGB (window 10000 16000: 57 vs 96 yr at AGB > 180 Mg/ha), so they are a biased reference.

stand stand_gami with the known age on stand-replacing pixels, defined as in the growth curves: the EFDA event
    (``rasters.efda_year``, latest year < known_ref_year) with dNBR = NBR_pre − NBR_post ≥ known_min_abs_dnbr
    (``rasters.nbr_change``, NBR change post − pre × known_dnbr_scale of that event, ≤ −0.27 × scale) and no later event up to the
    disturbance-year map (≤ 2021); age = known_ref_year − event year (flag 32); elsewhere stand_gami. GAMI misses most of these clear-cuts (cells ≥ 80 %
    cleared: GAMI a median 31 yr older than the known age). The known ages alone are written as known_age_30m.tif
    (they are on the true age axis, so they can replace ages in species_corrected_gami or biomass_qcell as well).
species_corrected_gami_known: species_corrected_gami with the known ages (known age where there is one, species_corrected_gami elsewhere), as stand is stand_gami with the known ages.
    The stand flags (forest_age_stand_flags_30m.tif) drop the species_corrected_gami bits 16 and 64; all bits are in
    forest_age_gami_flags_30m.tif.

Std (int16 yr, −9999 where no age): stand_gami σ = GAMI v3.1 std of the cell (gami_a.gami_std; kept as published) on
GAMI pixels, the donor spread (P84 − P16) / 2 at the fill level used on filled pixels. Calibrated σ = √(stand_gami σ²
+ σ₀²), σ₀ = gami_a.sigma0 (40 yr): GAMI's σ is far too small (0 on about half the known-age pixels), so a fixed
term is added; σ₀ is the value that puts 68 % of the EFDA known ages of events before Hansen (1985–1999) within
±1σ (the same 40 yr on 2000–2019 events; checked on NFI plots, validation only: 67 % within ±1σ,
93 % within ±2σ, under-covering stands > 120 yr). stand σ = calibrated σ, 1 yr (known_sd) on known-age pixels;
species_corrected_gami σ = √(calibrated σ² + σ_ΔG²), σ_ΔG = bootstrap se of the TFV's Δ_G
(gami_a.delta_g_se_csv, column delta_G_se_boot; 0 where none, as Δ_G); species_corrected_gami_known σ =
species_corrected_gami σ, known_sd on known-age pixels. The report checks σ against the known
ages (share of |stand_gami − known| within ±1σ, ±2σ) and against the fill test.

``fill_edges``: also fill GAMI edge cells from the donors instead of keeping their own (biased) GAMI age.

Mixed GAMI cells (flag 128): forest share f < ``gami_a.mixed_max_f`` (0.75), f = forest pixels / land pixels
(SER > 0) among the 30 m pixels whose centre falls in the cell (13.6 % of forest pixels). Their GAMI ages are much
younger than those of fully forested cells at the same 30 m forest AGB (about 0.4 × at f < 0.5, 0.7 × at
f 0.75–0.99). They keep their GAMI age (flag only). ``fill_mixed``: no donors, filled from
the donors like gaps instead (sensitivity: moves stand further from the IGN age classes, 0–19 yr below IGN).

Flags (uint8): low 3 bits = fill level (0 GAMI, 1 ~1 km, 2 ~5 km, 3 SER, 4 GRECO, 5 national, 6 unfilled);
8 = GAMI edge cell (own GAMI value, next to a hole); 16 = species_corrected_gami clipped at 0; 32 = known age (stand); 64 = species_corrected_gami > age_max_supported of the
pixel's stratum (oldest age in the curve-fit data, blended over the GRECO weights as in step 05; species_corrected_gami is on the
curves' age axis; the age is kept, flag only); 128 = mixed GAMI cell (f < mixed_max_f); 255 = not forest.
"""

from __future__ import annotations

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

from lib import products
from lib.config import output_dir, raster_path, resolve_under
from lib.curves import tfv_codes
from lib.curves import delta_g_lut
from lib.gami_a import fill as F
from lib.gami_q.common import (HIST_LABELS, NB, ND, Grid, Inputs, age_classes, curves, gami_path, hist10,
                               read_native)

STRIP = 4 * F.TILE2  # strips aligned on ~5 km tiles of the full grid: local levels never straddle a strip
FL_EDGE, FL_CLIP, FL_KNOWN, FL_BEYOND, FL_MIXED = 8, 16, 32, 64, 128  # max sum 6 + 248 = 254 < 255 (not forest)
KNOWN_MAX = 60  # known ages are ≤ ref_year − 1985 (35 yr)
TEST_PERMILLE = 50  # held-out 3 × 3-cell blocks (fill test)
TEST_BLOCK = 3
NSD = 301  # σ histogram bins (yr, last = ≥ 300)
SD_SOURCES = ["stand_gami GAMI px", "stand_gami filled px", "stand known px", "species_corrected_gami all px"]


def held_out(cells):
    """Fixed pseudo-random TEST_PERMILLE ‰ of cell ids (Knuth multiplicative hash)."""
    return ((np.asarray(cells, np.int64) * 2654435761) % (1 << 32)) % 1000 < TEST_PERMILLE


def settings(cfg):
    s = dict(known_min_abs_dnbr=0.27, known_ref_year=2020, known_dnbr_scale=1000,
             gami_std=None, delta_g_se_csv="age_shifts_agb_simple.csv", known_sd=1.0,
             mixed_max_f=0.75, sigma0=40.0)
    s.update(cfg.get("gami_a") or {})
    return s


def gami_std_path(cfg):
    """GAMI v3.1 std (gami_a.gami_std, default: the mean file with _mean → _std)."""
    p = settings(cfg)["gami_std"]
    return Path(p).expanduser() if p else gami_path(cfg).with_name(gami_path(cfg).name.replace("_mean", "_std"))


def delta_g_se_lut(cfg, size=F.MAX_CODE):
    """Bootstrap se of Δ_G (yr) per TFV code (column delta_G_se_boot); 0 where none (as Δ_G)."""
    lut = np.zeros(size)
    p = resolve_under(output_dir(cfg), settings(cfg)["delta_g_se_csv"])
    df = pd.read_csv(p)
    for t, v in zip(df["TFV"], df["delta_G_se_boot"]):
        if str(t).isdigit() and np.isfinite(v):
            lut[int(t)] = v
    return lut


def known_ages(dist, ev, dnbr, nodata, min_abs_dnbr, ref_year, scale=1000):
    """Known age (ref_year − ev) where the EFDA event ev (0 = none, < ref_year) is stand-replacing
    (NBR loss: ``dnbr`` = NBR change post − pre × scale ≤ −min_abs_dnbr · scale, i.e. dNBR = pre − post ≥
    min_abs_dnbr, as in the growth curves; NBR gains are not events) and is still the latest event in ``dist``
    (no later event), else −1."""
    e, d = ev.astype(np.int64), dist.astype(np.int64)
    ok = ((e > 0) & (e < ref_year) & (d <= e) & (dnbr != nodata)
          & (dnbr.astype(np.int64) <= -round(min_abs_dnbr * scale)))
    return np.where(ok, ref_year - e, -1)


def strips(r0, h):
    """(row offset in window, height) with boundaries on global multiples of STRIP."""
    g, end = r0, r0 + h
    while g < end:
        nxt = min((g // STRIP + 1) * STRIP, end)
        yield g - r0, nxt - g
        g = nxt


def forest_share(cfg, grid, rows=2048):
    """Forest share of each native cell (nr, nc): forest pixels (valid TFV code) / land pixels (SER > 0) among the
    30 m pixels of the domain whose centre falls in the cell; NaN without land."""
    n = np.zeros(grid.nr * grid.nc)
    nf = np.zeros(grid.nr * grid.nc)
    with rasterio.open(raster_path(cfg, "tfv")) as tf, rasterio.open(raster_path(cfg, "ser")) as sr:
        for r in range(0, grid.H, rows):
            h = min(rows, grid.H - r)
            ser = sr.read(1, window=grid.strip(r, h))
            iy, ix = np.nonzero(ser > 0)
            if not len(iy):
                continue
            fo = tfv_codes(tf.read(1, window=grid.strip(r, h)), tf.nodata, ser)[iy, ix] >= 0
            cl = grid.cells(r, iy, ix)
            ok = cl >= 0
            n += np.bincount(cl[ok], minlength=n.size)
            nf += np.bincount(cl[ok], weights=fo[ok], minlength=n.size)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (nf / n).reshape(grid.nr, grid.nc)


class Native:
    """GAMI native sub-grid, flat, with one trailing sentinel so that cell −1 (outside) indexes it: age (0),
    valid / edge / mixed / donor / probe masks (False) and the age of the nearest donor cell (−1).
    ``mixed_max_f``: valid cells with forest share < this are mixed; with ``exclude_mixed`` they are no donors and
    no probes."""

    def __init__(self, cfg, grid, mixed_max_f=None, exclude_mixed=False):
        age, valid, edge, _, _, lat0 = read_native(cfg, grid)
        mixed = np.zeros_like(valid)
        if mixed_max_f is not None:
            f = forest_share(cfg, grid)
            mixed = valid & (np.nan_to_num(f, nan=0.0) < mixed_max_f)
        with rasterio.open(gami_std_path(cfg)) as f:
            sd = f.read(1, window=grid.native_window).astype(np.float32)
            sd[~valid | ~np.isfinite(sd) | ((sd == f.nodata) if f.nodata is not None else False)] = np.nan
        nr, nc = valid.shape
        assert valid.size < (1 << 28), "native sub-grid too large for cell keys"
        blk = held_out(np.arange(-(-nr // TEST_BLOCK))[:, None] * (nc // TEST_BLOCK + 1)
                       + np.arange(-(-nc // TEST_BLOCK))[None, :])
        excl = edge | mixed if exclude_mixed else edge
        probe = valid & ~excl & blk[np.arange(nr)[:, None] // TEST_BLOCK, np.arange(nc)[None, :] // TEST_BLOCK]
        donor = valid & ~excl & ~probe
        if donor.any():  # nearest donor cell (cells ~ 0.000889° square: x spacing × cos(lat))
            iy, ix = distance_transform_edt(~donor, sampling=(1.0, np.cos(np.deg2rad(lat0))),
                                            return_distances=False, return_indices=True)
            nn = age[iy, ix]
            del iy, ix
        else:
            nn = np.full(age.shape, -1, np.int16)
        tail = lambda x, v: np.r_[x.ravel(), np.array([v], x.dtype)]  # noqa: E731
        self.age, self.nn_age, self.sd = tail(age, 0), tail(nn, -1), tail(sd, np.nan)
        self.valid, self.edge, self.mixed, self.donor, self.probe = (tail(m, False) for m in (valid, edge, mixed, donor, probe))


def _local_fill(target, row0, col0, W_full, iy, ix, cls, grp, cl, ages, donor):
    """Levels 1–2 (~1 km, ~5 km tiles: same group and AGB class) for the ``target`` pixels of a strip."""
    fills = []
    for tile in (F.TILE1, F.TILE2):
        key = F.local_keys(row0 + iy, col0 + ix, grp, cls, tile, W_full)
        tab = F.median_table(*F.cell_records(key[donor], cl[donor], ages[donor]))
        age, sp = F.lookup(tab, key, F.MIN_CELLS)
        fills.append((np.where(target, age, -1), sp))
    return F.cascade(fills, first=1)


def _ages_flags(has, ages, fa, lev, edge, dgc, amax, ka, sd=None, fsd=None, sdg=None, known_sd=1.0, mixed=False,
                sigma0=0.0):
    """stand_gami, species_corrected_gami, stand, flags and fill level from the own GAMI age (``has``) or the fill (fa, lev), and the known
    ages ka (−1 = none); with their std from the GAMI std ``sd``, the fill spread ``fsd`` and σ_ΔG ``sdg``.
    sd0 = GAMI std / fill spread (stand_gami σ, as published); sd0c = √(sd0² + sigma0²), the calibrated σ of
    stand (non-known pixels) and the base of the species_corrected_gami σ."""
    nan = np.full(len(has), np.nan)
    sd, fsd, sdg = (nan if v is None else v for v in (sd, fsd, sdg))
    a0 = np.where(has, ages, fa)
    lev = np.where(has, 0, lev)
    ok = a0 >= 0
    a1raw = a0 + dgc
    clip = ok & (a1raw < 0)
    a1 = np.where(ok, np.maximum(a1raw, 0), -1)
    beyond = ok & (a1 > amax)
    known = ka >= 0
    fl = (lev | edge * FL_EDGE | clip * FL_CLIP | known * FL_KNOWN | beyond * FL_BEYOND
          | np.asarray(mixed) * FL_MIXED).astype(np.uint8)
    sd0 = np.where(ok, np.where(has, sd, fsd), np.nan)
    sd0c = np.sqrt(sd0 ** 2 + sigma0 ** 2)
    sd1 = np.sqrt(sd0c ** 2 + np.nan_to_num(sdg) ** 2)
    return dict(a0=a0, a1=a1, a0k=np.where(known, ka, a0), a1k=np.where(known, ka, a1), fl=fl, lev=lev, ok=ok,
                okk=ok | known, known=known, ka=ka, clip=clip, beyond=beyond, sd0=sd0, sd0c=sd0c, sd1=sd1,
                sd0k=np.where(known, known_sd, sd0c), sd1k=np.where(known, known_sd, sd1))


def _sd_int(v):
    return np.where(np.isfinite(v), np.minimum(np.rint(np.nan_to_num(v)), 32000), ND)


def _raster_values(res):
    """The values of the OUT rasters, in order: ND where there is no age."""
    return (np.where(res["ok"], res["a0"], ND), np.where(res["ok"], res["a1"], ND), res["fl"],
            np.where(res["okk"], res["a0k"], ND), np.where(res["known"], res["ka"], ND),
            _sd_int(res["sd0"]), _sd_int(res["sd1"]), _sd_int(res["sd0k"]),
            (res["fl"] & ~np.uint8(FL_CLIP | FL_BEYOND)).astype(np.uint8),
            np.where(res["okk"], res["a1k"], ND), _sd_int(res["sd1k"]))


def _add_stats(st, res, m):
    """Age / level / flag statistics of the pixels ``m``."""
    ok = res["ok"][m]
    st["level"] += np.bincount(res["lev"][m], minlength=len(F.LEVELS))
    st["clip"] += res["clip"][m].sum()
    st["beyond"] += res["beyond"][m].sum()
    st["hist0"] += hist10(res["a0"][m][ok])
    st["hist1"] += hist10(res["a1"][m][ok])
    st["hist0k"] += hist10(res["a0k"][m][res["okk"][m]])
    k = m & res["known"] & res["ok"]  # known-age pixels that also have an stand_gami
    st["known"] += (m & res["known"]).sum()
    st["known_vs_a0"] += np.bincount(res["ka"][k] * 301 + np.minimum(res["a0"][k], 300),
                                     minlength=(KNOWN_MAX + 1) * 301).reshape(KNOWN_MAX + 1, 301)
    e, sdk, sdc = np.abs(res["a0"][k] - res["ka"][k]), res["sd0"][k], res["sd0c"][k]
    for key, w in (("known_in1", e <= sdk), ("known_in2", e <= 2 * sdk), ("known_sd", np.nan_to_num(sdk)),
                   ("known_in1c", e <= sdc), ("known_in2c", e <= 2 * sdc)):
        st[key] += np.bincount(res["ka"][k], weights=w, minlength=KNOWN_MAX + 1)
    srcs = (m & res["ok"] & (res["lev"] == 0), m & res["ok"] & (res["lev"] > 0), m & res["known"],
            m & res["ok"])
    for i, (sm, v) in enumerate(zip(srcs, (res["sd0"], res["sd0"], res["sd0k"], res["sd1"]))):
        x = v[sm]
        x = x[np.isfinite(x)]
        st["sd_hist"][i] += np.bincount(np.minimum(np.rint(x), NSD - 1).astype(np.int64), minlength=NSD)


def _test_rows(px, fa, lev, fsd, m):
    return pd.DataFrame(dict(true=px["ages"][m], donor=fa[m], nn=px["nn"][m], level=lev[m], cls=px["cls"][m],
                             group=px["grp"][m], sd=fsd[m]))


# (map, part) of the rasters written, in the order of _raster_values; uint8 for the flag rasters
OUT = (("stand_gami", ""), ("species_corrected_gami", ""), ("stand_gami", "flags_all"), ("stand", ""), ("stand", "known"), ("stand_gami", "sd"), ("species_corrected_gami", "sd"),
       ("stand", "sd"), ("stand", "flags"), ("species_corrected_gami_known", ""), ("species_corrected_gami_known", "sd"))
KNOWN_FILE = "known_age_30m.tif"


def out_paths(cfg, window=None):
    """Paths of the OUT rasters: stand in the published folder, stand_gami / species_corrected_gami / species_corrected_gami_known in Age_map_sensitivity/gami."""
    def one(key, part):
        if part == "flags_all":
            return products.folder(cfg, key, window) / products.A_FLAGS_ALL
        if part == "known":
            return products.folder(cfg, key, window) / KNOWN_FILE
        return products.path(cfg, key, part, window)
    return [one(k, p) for k, p in OUT]


def _tmp(p):
    return p.with_name(p.name + ".tmp")
TMP_COMPRESSION = dict(driver="GTiff", compress="zstd", zstd_level=1)  # temporary rasters: fast, read once


def build(cfg, window=None, with_nn=False, fill_edges=False, fill_mixed=False):
    """One pass over the forest pixels: levels 1–2 and the national donor tables strip by strip, stand_gami / species_corrected_gami / flags
    to temporary rasters; then levels 3–5 for the pixels left (deferred, < 1 % of forest), and a raster-only copy
    pass that writes the final rasters with them."""
    s = settings(cfg)
    kmin, kref, kscale = float(s["known_min_abs_dnbr"]), int(s["known_ref_year"]), float(s["known_dnbr_scale"])
    d = products.folder(cfg, "stand", window)  # reports
    paths = out_paths(cfg, window)
    grid = Grid(cfg, window)
    inp = Inputs(cfg)
    nbr = rasterio.open(raster_path(cfg, "nbr_change"))
    efy = rasterio.open(raster_path(cfg, "efda_year"))
    fmax = float(s["mixed_max_f"])
    nat = Native(cfg, grid, fmax, exclude_mixed=fill_mixed)
    dg = np.rint(delta_g_lut(cfg, F.MAX_CODE)).astype(np.int64)
    sdg = delta_g_se_lut(cfg)
    ksd = float(s["known_sd"])
    sig0 = float(s["sigma0"])
    cv = curves(cfg, inp.gids)
    W_full = grid.prof30["width"]
    print(f"native sub-grid rows {grid.R0}+{grid.nr}, cols {grid.C0}+{grid.nc}; "
          f"{nat.valid.sum():,} GAMI cells, {nat.edge.sum():,} edge, {nat.mixed.sum():,} mixed (f < {fmax})")
    prof = grid.profile30()
    prof8 = grid.profile30("uint8", 255, predictor=1)
    profs = [prof8 if p.startswith("flags") else prof for _, p in OUT]
    tags = dict(method=__doc__.split("\n")[0], fill="AGB-matched donors (lib/gami_a/fill.py)",
                fill_edges=str(fill_edges), fill_mixed=str(fill_mixed), mixed_max_f=str(fmax), sigma0=str(sig0),
                known_ages=f"dNBR (pre - post) >= {kmin}, age = {kref} - year")
    acc = [F.Accumulator() for _ in range(3)]  # SER, GRECO, national donor tables
    st = dict(level=np.zeros(len(F.LEVELS)), clip=0, beyond=0, n=0, edge=0, mixed=0, hist0=np.zeros(NB), hist1=np.zeros(NB),
              hist0k=np.zeros(NB), known=0, known_vs_a0=np.zeros((KNOWN_MAX + 1, 301), np.int64),
              known_in1=np.zeros(KNOWN_MAX + 1), known_in2=np.zeros(KNOWN_MAX + 1), known_sd=np.zeros(KNOWN_MAX + 1),
              known_in1c=np.zeros(KNOWN_MAX + 1), known_in2c=np.zeros(KNOWN_MAX + 1),
              sd_hist=np.zeros((len(SD_SOURCES), NSD)),
              agb_gap=np.zeros(F.N_CLS), agb_edge=np.zeros(F.N_CLS), agb_donor=np.zeros(F.N_CLS))
    test, deferred = [], []
    with ExitStack() as stack:
        tmp = [stack.enter_context(rasterio.open(_tmp(n), "w", **dict(p, **TMP_COMPRESSION)))
               for n, p in zip(paths, profs)]
        onn = (stack.enter_context(rasterio.open(products.path(cfg, "stand_gami", "nn", window), "w", **prof))
               if with_nn else None)
        if onn is not None:
            onn.update_tags(**tags)
        for r, h in tqdm(list(strips(grid.r0, grid.H)), desc="fill"):
            bufs = [np.full((h, grid.W), p["nodata"], p["dtype"]) for p in profs]
            nn_b = np.full((h, grid.W), ND, np.int16)
            iy, ix, code, y, wp, ser, dist = inp.forest(grid.strip(r, h), with_dist=True)
            if len(iy):
                cl = grid.cells(r, iy, ix)
                gami, donor = nat.valid[cl], nat.donor[cl]
                px = dict(row=r + iy, col=ix, code=code, ser=ser, greco=wp.argmax(0), cls=F.agb_class(y),
                          grp=F.GROUP_LUT[code], edge=nat.edge[cl], mixed=nat.mixed[cl], probe=nat.probe[cl],
                          ages=np.where(gami, nat.age[cl], -1), nn=nat.nn_age[cl], dgc=dg[code],
                          amax=cv.pixels(code, wp).age_max(), sd=nat.sd[cl], sdg=sdg[code],
                          ka=known_ages(dist, efy.read(1, window=grid.strip(r, h))[iy, ix],
                                        nbr.read(1, window=grid.strip(r, h))[iy, ix], nbr.nodata, kmin, kref, kscale))
                px["has"] = gami & ~px["mixed"] if fill_mixed else gami.copy()  # pixels keeping their own GAMI age
                if fill_edges:
                    px["has"] &= ~px["edge"]
                for a, key in zip(acc, F.regional_keys(*(px[k][donor] for k in ("ser", "greco", "code", "cls")))):
                    a.add(key, px["ages"][donor])
                target = ~px["has"] | px["probe"]
                fa, lev, fsd = _local_fill(target, grid.r0 + r, grid.c0, W_full, iy, ix, px["cls"], px["grp"], cl,
                                           px["ages"], donor)
                res = _ages_flags(px["has"], px["ages"], fa, lev, px["edge"], px["dgc"], px["amax"], px["ka"],
                                  px["sd"], fsd, px["sdg"], ksd, px["mixed"], sig0)
                for b, v in zip(bufs, _raster_values(res)):
                    b[iy, ix] = v
                nn_b[iy, ix] = np.where(px["has"], px["ages"], np.where(px["nn"] >= 0, px["nn"], ND))
                later = target & (lev == F.UNFILLED)  # levels 3–5 after the pass
                _add_stats(st, res, ~(later & ~px["has"]))  # pixels whose output is final now
                if (px["probe"] & ~later).any():
                    test.append(_test_rows(px, fa, lev, fsd, px["probe"] & ~later))
                if later.any():
                    deferred.append({k: v[later] for k, v in px.items()})
                st["n"] += len(iy)
                st["edge"] += px["edge"].sum()
                st["mixed"] += px["mixed"].sum()
                for k, m in (("agb_gap", ~gami), ("agb_edge", px["edge"]), ("agb_donor", donor)):
                    st[k] += np.bincount(px["cls"][m], minlength=F.N_CLS)
            win = Window(0, r, grid.W, h)
            for o, b in zip(tmp, bufs):
                o.write(b, 1, window=win)
            if onn is not None:
                onn.write(nn_b, 1, window=win)
    inp.close()
    nbr.close()
    efy.close()

    # ---- levels 3–5 (SER, GRECO, national) for the deferred pixels
    patch = None
    if deferred:
        reg = [a.table() for a in acc]
        px = {k: np.concatenate([x[k] for x in deferred]) for k in deferred[0]}
        keys = F.regional_keys(px["ser"], px["greco"], px["code"], px["cls"])
        fa, lev, fsd = F.cascade([F.lookup(t, k, F.MIN_PIXELS, use_weight=True) for t, k in zip(reg, keys)], first=3)
        res = _ages_flags(px["has"], px["ages"], fa, lev, px["edge"], px["dgc"], px["amax"], px["ka"],
                          px["sd"], fsd, px["sdg"], ksd, px["mixed"], sig0)
        out = ~px["has"]
        _add_stats(st, res, out)
        if px["probe"].any():
            test.append(_test_rows(px, fa, lev, fsd, px["probe"]))
        patch = (px["row"][out], px["col"][out], [v[out] for v in _raster_values(res)])
    _write_final(paths, grid, profs, patch, tags)
    report(d, st, pd.concat(test, ignore_index=True) if test else pd.DataFrame(), fill_edges, fill_mixed, fmax, sig0)


def _write_final(paths, grid, profs, patch, tags, rows=2048):
    """Copy the temporary rasters to the final ones, setting the deferred pixels ``patch`` = (rows, cols,
    [values of the OUT rasters]) (raster I/O only), and remove the temporary rasters."""
    if patch is not None:
        o = np.argsort(patch[0], kind="stable")
        prow, pcol, pvals = patch[0][o], patch[1][o], [v[o] for v in patch[2]]
    else:
        prow = pcol = np.zeros(0, np.int64)
        pvals = [np.zeros(0)] * len(OUT)
    for n, p, v in zip(paths, profs, pvals):
        with rasterio.open(_tmp(n)) as src, rasterio.open(n, "w", **p) as dst:
            dst.update_tags(**tags)
            for r in range(0, grid.H, rows):
                h = min(rows, grid.H - r)
                win = Window(0, r, grid.W, h)
                b = src.read(1, window=win)
                i0, i1 = np.searchsorted(prow, [r, r + h])
                b[prow[i0:i1] - r, pcol[i0:i1]] = v[i0:i1]
                dst.write(b, 1, window=win)
        _tmp(n).unlink()


def _err(t):
    rows = []
    for m in ("donor", "nn"):
        ok = (t[m] >= 0) & (t.true >= 0)
        e = (t.loc[ok, m] - t.loc[ok, "true"]).astype(float)
        row = dict(method=m, n=int(ok.sum()), bias=e.mean(), mae=e.abs().mean(), median_ae=e.abs().median(),
                   rmse=np.sqrt((e ** 2).mean()), within_10yr=(e.abs() <= 10).mean())
        if m == "donor" and "sd" in t:  # σ of the fill (donor spread) against the held-out GAMI age
            sd = t.loc[ok, "sd"]
            row.update(sd_median=sd.median(), within_1sd=(e.abs() <= sd).mean(), within_2sd=(e.abs() <= 2 * sd).mean())
        rows.append(row)
    return pd.DataFrame(rows).set_index("method")


def known_table(kv, step=5, kin1=None, kin2=None, ksd=None, kin1c=None, kin2c=None):
    """stand_gami vs known age on known-age pixels: kv[known age, stand_gami (capped 300)] pixel counts → per known-age class;
    with the per-known-age counts within ±1σ / ±2σ of stand_gami's σ and the σ sum, the σ check."""
    rows = []
    a = np.arange(kv.shape[1])
    for k0 in range(0, kv.shape[0], step):
        h = kv[k0:k0 + step]
        n = h.sum()
        if not n:
            continue
        ka = np.arange(k0, k0 + len(h))
        hd = h.sum(0)
        c = np.cumsum(hd)
        diff = a[None, :] - ka[:, None]
        rows.append({"known age": f"{k0}-{k0 + step - 1}", "px": int(n),
                     "stand_gami P25": a[np.searchsorted(c, 0.25 * n)], "stand_gami median": a[np.searchsorted(c, 0.5 * n)],
                     "stand_gami P75": a[np.searchsorted(c, 0.75 * n)],
                     "stand_gami − known, mean": float((h * diff).sum() / n),
                     "|stand_gami − known| ≤ 10 yr %": float(h[np.abs(diff) <= 10].sum() / n * 100),
                     "stand_gami ≥ 40 yr %": float(h[:, 40:].sum() / n * 100)})
        if kin1 is not None:
            sl = slice(k0, k0 + len(h))
            rows[-1].update({"σ_stand_gami mean": float(ksd[sl].sum() / n), "within ±1σ %": float(kin1[sl].sum() / n * 100),
                             "within ±2σ %": float(kin2[sl].sum() / n * 100)})
        if kin1c is not None:
            rows[-1].update({"within ±1σ_cal %": float(kin1c[sl].sum() / n * 100),
                             "within ±2σ_cal %": float(kin2c[sl].sum() / n * 100)})
    return pd.DataFrame(rows)


def _sd_summary(h):
    rows = {}
    for name, x in zip(SD_SOURCES, h):
        c = np.cumsum(x)
        q = (lambda f: int(np.searchsorted(c, f * c[-1]))) if c[-1] else (lambda f: np.nan)  # noqa: E731
        rows[name] = {"px": int(c[-1]) if c[-1] else 0, "median": q(0.5), "P10": q(0.1), "P90": q(0.9),
                      "σ = 0 %": float(x[0] / c[-1] * 100) if c[-1] else np.nan}
    return pd.DataFrame(rows).T


def _calibration_check(s, sigma0, first_free=21):
    """Coverage of the calibrated σ (√(σ² + sigma0²)) on the known ages of events before Hansen (known age ≥ first_free,
    events ≤ 1999): the calibration set of sigma0 (fit there: 68 % within ±1σ)."""
    n = s["known_vs_a0"][first_free:].sum()
    if not n:
        return ""
    return (f"\nCalibrated σ (σ₀ = {sigma0:g} yr) on known ages ≥ {first_free} yr (events ≤ 1999, before Hansen; "
            f"{n:,} px): {s['known_in1c'][first_free:].sum() / n:.1%} within ±1σ, "
            f"{s['known_in2c'][first_free:].sum() / n:.1%} within ±2σ (all known ages: "
            f"{s['known_in1c'].sum() / s['known_vs_a0'].sum():.1%}, {s['known_in2c'].sum() / s['known_vs_a0'].sum():.1%}).")


def report(d, s, test, fill_edges, fill_mixed=False, fmax=0.75, fsig0=0.0):
    n = s["n"]
    lev = pd.Series(s["level"] / n * 100, index=F.LEVELS).round(2)
    h = pd.DataFrame({"stand_gami_%": s["hist0"] / s["hist0"].sum() * 100, "species_corrected_gami_%": s["hist1"] / s["hist1"].sum() * 100,
                      "stand_%": s["hist0k"] / s["hist0k"].sum() * 100}, index=HIST_LABELS)
    ag = pd.DataFrame({"gap px %": s["agb_gap"], "edge px %": s["agb_edge"], "donor px %": s["agb_donor"]},
                      index=F.AGB_LABELS)
    ag = (ag / ag.sum() * 100).round(1)
    classes = pd.DataFrame({"stand_gami": age_classes(h["stand_gami_%"]), "species_corrected_gami": age_classes(h["species_corrected_gami_%"]),
                            "stand": age_classes(h["stand_%"])}).round(1)
    txt = [f"GAMI age at 30 m (stand_gami raw GAMI, species_corrected_gami = stand_gami + Δ_G(TFV) clipped at 0, stand = stand_gami with known ages), gaps filled by AGB-matched donors. "
           f"{n:,.0f} forest pixels ({n * 0.09 / 1e3:,.0f} kha).",
           "\nPixel source (% of forest pixels):\n" + lev.to_string(),
           f"\nGAMI edge cells (next to a GAMI hole): {s['edge'] / n:.1%} of forest pixels, "
           + ("filled from donors (fill_edges)." if fill_edges else "keep their own GAMI age."),
           f"Mixed GAMI cells (forest share < {fmax:g}, flag 128): {s['mixed'] / n:.1%} of forest pixels, "
           + ("filled from donors (fill_mixed)." if fill_mixed else "keep their own GAMI age."),
           f"species_corrected_gami clipped at 0: {s['clip'] / n:.2%} of forest pixels.",
           f"species_corrected_gami > age_max_supported (flag 64, kept): {s['beyond'] / n:.2%} of forest pixels.",
           f"Known age (stand, flag 32: stand-replacing event, age = ref year − event year): {s['known'] / n:.2%} of "
           "forest pixels.\nA0 vs known age on those pixels (σ check: a calibrated σ puts ~68 % within ±1σ, ~95 % "
           "within ±2σ):\n" + known_table(s["known_vs_a0"], kin1=s["known_in1"], kin2=s["known_in2"],
                                           ksd=s["known_sd"], kin1c=s["known_in1c"],
                                           kin2c=s["known_in2c"]).round(1).to_string(index=False)
           + _calibration_check(s, fsig0),
           "\nStd (yr) by source: median, P10, P90:\n" + _sd_summary(s["sd_hist"]).to_string(),
           "\nAGB class of gap pixels vs donor pixels (%):\n" + ag.to_string(),
           "\nAge classes (% of forest pixels with an age):\n" + classes.to_string()]
    if len(test):
        txt.append(f"\nFill test on interior GAMI cells of {TEST_PERMILLE / 10:g} % held-out {TEST_BLOCK} × "
                   f"{TEST_BLOCK}-cell blocks (filled as gaps, vs their own GAMI age; {len(test):,} px). "
                   "Donor = AGB-matched fill, nn = nearest donor cell:\n" + _err(test).round(2).to_string())
        for col, labels in (("cls", F.AGB_LABELS), ("group", F.GROUPS), ("level", F.LEVELS)):
            parts = []
            for v, g in test.groupby(col):
                e = _err(g)
                parts.append({col: labels[int(v)], "n": len(g), "donor_mae": e.loc["donor", "mae"],
                              "nn_mae": e.loc["nn", "mae"], "donor_bias": e.loc["donor", "bias"],
                              "nn_bias": e.loc["nn", "bias"]})
            txt.append(f"\nBy {col}:\n" + pd.DataFrame(parts).round(2).to_string(index=False))
        test.to_parquet(d / "gami_a_fill_test.parquet")
    h.round(3).to_csv(d / products.name("stand", "hist10", "csv"))
    out = "\n".join(txt)
    (d / products.name("stand", "report", "txt")).write_text(out)
    print(out)
