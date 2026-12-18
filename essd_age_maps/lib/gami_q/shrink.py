"""Shrunk q per GAMI cell on the native grid (sensitivity step s1, map biomass_qcell): shrink ln q_raw toward a local median with weights
measured from the data (no GAMI std, no fixed constants beyond the window sizes).

  0. trusted cells    interior (non-edge) GAMI cells (edge cells read ~half the interior age);
                      reference cells = trusted and age ≥ ref_min_age
  1. local reference  m = median of ln q_raw over reference cells within ~1 km (10 × 15 cells);
                          < min_n cells → ~5 km (50 × 75); then the median of the cell's SER, its GRECO, national
  2. scatter          r = ln q_raw − m; per 10-yr GAMI age class: s = 1.4826 · median |r − median r|
  3. site spread      τ = smallest s over the classes
  4. combine          w = τ² / s²;  ln q = w · ln q_raw + (1 − w) · m;  sd ln q = τ · √(1 − w)
Scatter is measured on trusted cells only. Gap cells (forest, no GAMI age), edge cells
and q_raw = 0 or NaN take m (w = 0, sd = τ). No clip.
The moving median uses a binned CDF (bins of 0.05 in ln q, linear inside the bin; ln q clipped to [−6, 4]),
computed on blocks with a halo of half a window, on threads (same values as on the whole grid); a block only
scans the bins above its smallest value.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from scipy.ndimage import uniform_filter
from tqdm import tqdm

from lib.config import raster_path, weights_dir
from lib import products
from lib.gami_q.common import settings, transform_xy, weighted_quantiles
from lib.curves import list_greco_ids
from lib.naming import weight_filename

LO, HI, STEP = -6.0, 4.0, 0.05
EDGES = np.arange(LO + STEP, HI + STEP / 2, STEP)  # upper bin edges of the binned CDF
BLOCK, THREADS = 1024, 8  # moving median: core block (cells) and threads
CLASSES = list(range(0, 160, 10))  # 0-9 … 140-149, 150+
LEVEL_NAMES = ["", "~1 km", "~5 km", "SER", "GRECO", "national"]
AGE_CLS = ["0-19", "20-39", "40-59", "60-99", "100+"]


def box_count(mask, size):
    return uniform_filter(mask.astype(np.float32), size, mode="constant") * (size[0] * size[1])


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def moving_median(lq, size, block=BLOCK, desc=None):
    """Median of the finite values of lq in a moving box (binned CDF). Returns median, count.

    Blocks of ``block`` cells with a halo of half a window run on threads; the box sums are integer counts,
    so each block gives the same values as the whole grid."""
    nr, nc = lq.shape
    hr, hc = size[0] // 2 + 1, size[1] // 2 + 1
    med = np.full(lq.shape, np.nan, np.float32)
    n = np.zeros(lq.shape, np.float32)

    def run(rc):
        r0, c0 = rc
        r1, c1 = min(r0 + block, nr), min(c0 + block, nc)
        R0, R1, C0, C1 = max(r0 - hr, 0), min(r1 + hr, nr), max(c0 - hc, 0), min(c1 + hc, nc)
        sub = lq[R0:R1, C0:C1]
        if not np.isfinite(sub).any():
            return
        m, k = _moving_median_dense(sub, size)
        med[r0:r1, c0:c1] = m[r0 - R0:r1 - R0, c0 - C0:c1 - C0]
        n[r0:r1, c0:c1] = k[r0 - R0:r1 - R0, c0 - C0:c1 - C0]

    tasks = [(r, c) for r in range(0, nr, block) for c in range(0, nc, block)]
    with ThreadPoolExecutor(THREADS) as pool:
        list(tqdm(pool.map(run, tasks), total=len(tasks), desc=desc or f"moving median {size}", mininterval=30))
    return med, n


def _moving_median_dense(lq, size):
    """``moving_median`` on one array; bins at or below the smallest value are skipped (their CDF is 0)."""
    ok = np.isfinite(lq)
    v = np.clip(np.where(ok, lq, 0), LO, HI)
    n = box_count(ok, size)
    half = n / 2.0
    med = np.full(lq.shape, np.nan, np.float32)
    prev = np.zeros(lq.shape, np.float32)
    for e in EDGES[np.searchsorted(EDGES, v[ok].min(), side="right"):]:
        cur = box_count(ok & (v < e), size)
        hit = np.isnan(med) & (n > 0) & (cur >= half)
        if hit.any():
            frac = (half[hit] - prev[hit]) / np.maximum(cur[hit] - prev[hit], 1e-6)
            med[hit] = (e - STEP) + np.clip(frac, 0, 1) * STEP
        prev = cur
        if not np.isnan(med[n > 0]).any():
            break
    med[np.isnan(med) & (n > 0)] = HI
    return med, n


def region_ids(cfg, d, prof, forest, strip=1000):
    """SER code and dominant GRECO index at the centre of each forest native cell; cached. −1 = none."""
    cache = d / "gami_native_regions.npz"
    if cache.exists():
        z = np.load(cache)
        if z["ser"].shape == forest.shape:
            return z["ser"], z["gre"]
    nr, nc = forest.shape
    ir, ic = np.nonzero(forest)
    tr = prof["transform"]
    lon = tr.c + (ic + 0.5) * tr.a
    lat = tr.f + (ir + 0.5) * tr.e
    x, y = transform_xy("EPSG:4326", "EPSG:2154", lon, lat)
    srcs = [rasterio.open(raster_path(cfg, "ser"))] + [rasterio.open(weights_dir(cfg) / weight_filename(g))
                                                       for g in list_greco_ids(cfg)]
    inv, H, W, snd = ~srcs[0].transform, srcs[0].height, srcs[0].width, srcs[0].nodata
    cc, rr = inv * (x, y)
    rr, cc = np.floor(rr).astype(np.int64), np.floor(cc).astype(np.int64)
    inside = (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
    ser = np.full(len(ir), -1, np.int32)
    gre = np.full(len(ir), -1, np.int8)
    for r0 in range(0, H, strip):
        m = inside & (rr >= r0) & (rr < r0 + strip)
        if not m.any():
            continue
        c0, c1 = int(cc[m].min()), int(cc[m].max()) + 1
        win = Window(c0, r0, c1 - c0, min(strip, H - r0))
        yy, xx = rr[m] - r0, cc[m] - c0
        sv = srcs[0].read(1, window=win)[yy, xx].astype(np.int32)
        ser[m] = np.where(sv == snd, -1, sv)
        ws = np.stack([s.read(1, window=win)[yy, xx] for s in srcs[1:]]).astype(np.float64)
        ws[~np.isfinite(ws) | (ws < 0)] = 0
        gre[m] = np.where(ws.max(0) > 0, ws.argmax(0), -1)
    for s in srcs:
        s.close()
    S = np.full((nr, nc), -1, np.int32)
    G = np.full((nr, nc), -1, np.int8)
    S[ir, ic] = ser
    G[ir, ic] = gre
    np.savez_compressed(cache, ser=S, gre=G)
    return S, G


def group_median(lq_ref, key, target, min_n):
    """Median of lq_ref per key (keys ≥ 0, ≥ min_n values), looked up at target cells. NaN if none."""
    ok = np.isfinite(lq_ref) & (key >= 0)
    s = pd.Series(lq_ref[ok]).groupby(key[ok])
    med = s.median()[s.size() >= min_n]
    return pd.Series(key[target]).map(med).to_numpy(np.float32)


def build(cfg, window=None):
    st = settings(cfg)
    min_n, ref_min_age = int(st["min_n"]), float(st["ref_min_age"])
    d = products.folder(cfg, "biomass_qcell", window)
    _log("read gami_q_native.tif")
    with rasterio.open(products.native_path(cfg, window)) as s:
        prof = s.profile.copy()
        qr, A, nf, edge = s.read(1), s.read(2), s.read(6), s.read(7) > 0
    nf = np.nan_to_num(nf).astype(np.float32)
    forest = nf > 0
    gami = forest & np.isfinite(A)
    with np.errstate(all="ignore"):
        lq = np.where(gami & (qr > 0), np.log(qr), np.nan).astype(np.float32)
    ok = np.isfinite(lq)

    # 1. local reference
    m = np.full(qr.shape, np.nan, np.float32)
    lev = np.zeros(qr.shape, np.uint8)
    # trusted cells: interior GAMI cells (edge cells read ~half the interior age)
    trusted = ~edge
    lq_ref = np.where(trusted & (A >= ref_min_age), lq, np.nan).astype(np.float32)
    for i, size in enumerate(st["levels"], 1):
        _log(f"level {i}: moving median over {size[0]} × {size[1]} cells")
        med, n = moving_median(lq_ref, tuple(size), desc=f"level {i}")
        take = forest & np.isnan(m) & (n >= min_n)
        m[take] = med[take]
        lev[take] = i
        del med, n
    nlev = len(st["levels"])
    _log("SER / GRECO of the native cells")
    ser, gre = region_ids(cfg, d, prof, forest)
    for i, key in ((nlev + 1, ser), (nlev + 2, gre)):
        take = forest & np.isnan(m)
        if take.any():
            v = group_median(lq_ref, key, take, min_n)
            idx = np.flatnonzero(take.ravel())[np.isfinite(v)]
            m.ravel()[idx] = v[np.isfinite(v)]
            lev.ravel()[idx] = i
    nat = float(np.nanmedian(lq_ref))
    take = forest & np.isnan(m)
    m[take] = nat
    lev[take] = nlev + 3

    _log("levels: " + ", ".join(f"{LEVEL_NAMES[k]} {np.sum(forest & (lev == k)):,}" for k in range(1, nlev + 4)))
    # 2–3. scatter per age class, site spread
    r = lq - m
    cls = np.digitize(np.where(gami, A, -1), CLASSES[1:])
    rows = []
    s_cls = np.full(len(CLASSES), np.nan)
    for k in range(len(CLASSES)):
        sel = ok & trusted & (cls == k)
        if sel.sum() < 100:
            continue
        rr = r[sel]
        s_cls[k] = 1.4826 * np.median(np.abs(rr - np.median(rr)))
        rows.append(dict(age=f"{CLASSES[k]}-{CLASSES[k] + 9}" if k < len(CLASSES) - 1 else f"{CLASSES[k]}+",
                         cells=int(sel.sum()), forest_kha=float(nf[sel].sum() * 0.09 / 1e3),
                         bias=float(np.median(rr)), s=float(s_cls[k])))
    tau = float(np.nanmin(s_cls))
    w_cls = np.where(np.isfinite(s_cls), np.minimum(tau ** 2 / s_cls ** 2, 1.0), 0.0)
    ct = pd.DataFrame(rows)
    ct["w"] = [w_cls[CLASSES.index(int(x.split("-")[0].rstrip("+")))] for x in ct.age]
    ct.to_csv(d / "gami_q_shrunk_classes.csv", index=False)

    # 4. combine
    w = np.where(ok & trusted, w_cls[cls], 0.0).astype(np.float32)  # edge / old cells: local reference only
    lqf = np.where(ok, w * lq + (1 - w) * m, m)
    q = np.where(forest, np.exp(lqf), np.nan).astype(np.float32)
    sd = np.where(forest, tau * np.sqrt(1 - w), np.nan).astype(np.float32)
    out = [q, np.where(forest, w, np.nan), np.where(forest, np.exp(m), np.nan), sd, np.where(forest, lev, np.nan)]
    _log("write gami_q_shrunk.tif")
    prof.update(count=len(out), dtype="float32", nodata=np.nan)
    with rasterio.open(products.q_source_path(cfg, "biomass_qcell", window), "w", **prof) as o:
        for j, v in enumerate(out, 1):
            o.write(v.astype(np.float32), j)
        o.descriptions = ("q", "w", "q_local", "sd_lnq", "level")
    report(d, st, tau, nat, ct, q, qr, w, A, nf, gami, forest, lev, nlev)


def report(d, st, tau, nat, ct, q, qr, w, A, nf, gami, forest, lev, nlev):
    t = pd.DataFrame(dict(q=q[forest], qr=qr[forest], w=w[forest], A=A[forest], n=nf[forest], gap=~gami[forest]))
    t["age"] = pd.cut(t.A, [0, 20, 40, 60, 100, 1000], right=False, labels=AGE_CLS).astype(str)
    t.loc[t.gap, "age"] = "gap"
    qs = (0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999)
    rows = []
    for name, x in [("all", t)] + [(c, t[t.age == c]) for c in AGE_CLS + ["gap"]]:
        if not len(x):
            continue
        n = x.n.to_numpy()
        rq, fq = weighted_quantiles(x.qr.to_numpy(), n, qs), weighted_quantiles(x.q.to_numpy(), n, qs)
        rows.append(dict(group=name, kha=n.sum() * 0.09 / 1e3, w_mean=np.average(x.w, weights=n),
                         raw_P5=rq[2], raw_P50=rq[4], raw_P95=rq[6],
                         P0_1=fq[0], P1=fq[1], P5=fq[2], P25=fq[3], P50=fq[4], P75=fq[5], P95=fq[6], P99=fq[7],
                         P99_9=fq[8], max=float(np.nanmax(x.q)),
                         raw_gt5=np.sum(n * (x.qr > 5)) / n.sum(), gt5=np.sum(n * (x.q > 5)) / n.sum(),
                         raw_lt02=np.sum(n * (x.qr < 0.2)) / n.sum(), lt02=np.sum(n * (x.q < 0.2)) / n.sum()))
    rep = pd.DataFrame(rows).set_index("group")
    names = [""] + [f"~{s[0] // 10} km" for s in st["levels"]] + ["SER", "GRECO", "national"]
    levs = t.assign(lev=lev[forest]).groupby("lev").n.sum() / t.n.sum()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    txt = (f"Shrunk q on the GAMI native grid (local median of interior cells ≥ {st['ref_min_age']} yr + empirical weights; edge cells take the local median). "
           f"tau = {tau:.3f} (robust sd of ln q around the local median, least noisy age class); national median q "
           f"{np.exp(nat):.2f}.\nq_local level shares (forest): "
           + ", ".join(f"{names[int(k)]} {v:.1%}" for k, v in levs.items())
           + "\n\nPer 10-yr GAMI age class: bias = median of ln q_raw − local median, s = robust sd, "
           "w = τ²/s²\n" + ct.round(3).to_string(index=False)
           + "\n\nQuantiles weighted by forest pixels; raw = before shrinking.\n" + rep.round(3).to_string())
    (d / "gami_q_shrunk_report.txt").write_text(txt)
    rep.to_csv(d / "gami_q_shrunk_report.csv")
    print(txt)
