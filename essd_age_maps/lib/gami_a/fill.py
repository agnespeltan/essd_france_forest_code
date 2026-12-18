"""AGB-matched donor fill of GAMI gaps (pure functions, no I/O).

A gap pixel (forest pixel whose GAMI cell has no age) takes the pixel-weighted median GAMI age of donor pixels
with the same TFV group (local levels) or TFV (regional levels) and the same AGB class, from the first level
with enough donors:

  1  ~1 km tile (33 × 33 px)    group × AGB class    ≥ MIN_CELLS donor GAMI cells
  2  ~5 km tile (165 × 165 px)  group × AGB class    ≥ MIN_CELLS donor GAMI cells
  3  SER                        TFV × AGB class      ≥ MIN_PIXELS donor pixels
  4  GRECO (dominant weight)    TFV × AGB class      ≥ MIN_PIXELS donor pixels
  5  national                   TFV × AGB class      ≥ MIN_PIXELS donor pixels

Donors: forest pixels of GAMI cells not next to a GAMI hole (edge cells are less reliable); each carries its
cell's raw GAMI age. The fill's σ is the donor spread (P84 − P16) / 2 at the level used. Levels 1–2 are resolved strip by strip; levels 3–5 need the national donor tables, so
the few pixels left after level 2 are resolved once all strips are read (lib/gami_a/build.py). Tiles are aligned on the full 30 m grid, so a window gives the same tiles as France.
"""

from __future__ import annotations

import numpy as np

from lib.curves import TFV_GROUP, tfv_fallback

TILE1, TILE2 = 33, 165  # 30 m px: ~1 km, ~5 km (TILE2 = 5 · TILE1)
AGB_EDGES = np.array([10.0, 20.0, 40.0, 60.0, 90.0, 130.0, 180.0])  # Mg/ha → classes 0..7
N_CLS = len(AGB_EDGES) + 1
AGB_LABELS = [f"{lo:g}-{hi:g}" for lo, hi in zip(np.r_[0.0, AGB_EDGES[:-1]], AGB_EDGES)] + [f"{AGB_EDGES[-1]:g}+"]
GROUPS = ["Pure deciduous", "Mixed deciduous", "Pure conifers", "Mixed conifers"]
MIN_CELLS, MIN_PIXELS = 5, 20
Q_LO, Q_HI = 0.16, 0.84  # donor spread = (P84 − P16) / 2: ±1σ of a normal distribution
MAX_CODE, AGE_BITS = 512, 10  # TFV codes < 512; GAMI ages < 1024
LEVELS = ["GAMI", "~1 km", "~5 km", "SER", "GRECO", "national", "unfilled"]
UNFILLED = 6

# TFV → group (lib.curves.TFV_GROUP); other codes: mixed deciduous / mixed conifers by the curve fallback
GROUP_LUT = np.array([TFV_GROUP.get(c, 1 if tfv_fallback(c) == 100 else 3) for c in range(MAX_CODE)], np.int64)


def agb_class(agb):
    return np.searchsorted(AGB_EDGES, np.asarray(agb, np.float64), side="right").astype(np.int64)


def median_table(key, age, w):
    """Per key: w-weighted (lower) median of age, the number of records, the total weight and the donor spread
    (P84 − P16) / 2 of the w-weighted ages (the fill's σ).

    Returns (sorted unique keys, medians, n records, total weight, spread)."""
    key, age, w = np.asarray(key, np.int64), np.asarray(age, np.int64), np.asarray(w, np.float64)
    if not len(key):
        e = np.zeros(0, np.int64)
        return e, e, e, np.zeros(0), np.zeros(0)
    o = np.lexsort((age, key))
    key, age, w = key[o], age[o], w[o]
    uk, start, n = np.unique(key, return_index=True, return_counts=True)
    cw = np.cumsum(w)
    tot = np.add.reduceat(w, start)
    base = np.r_[0.0, cw][start]

    def quantile(p):
        return age[np.minimum(np.searchsorted(cw, base + p * tot - 1e-9, side="left"), len(cw) - 1)]

    return uk, quantile(0.5), n, tot, (quantile(Q_HI) - quantile(Q_LO)) / 2.0


def lookup(table, qkey, min_n, use_weight=False):
    """Median and spread for each query key from ``median_table`` output; −1 / NaN where missing or too few
    donors."""
    uk, med, n, tot, spread = table
    out = np.full(len(qkey), -1, np.int64)
    sp = np.full(len(qkey), np.nan)
    if not len(uk) or not len(qkey):
        return out, sp
    i = np.minimum(np.searchsorted(uk, qkey), len(uk) - 1)
    enough = (tot[i] if use_weight else n[i]) >= min_n
    ok = (uk[i] == qkey) & enough
    out[ok] = med[i[ok]]
    sp[ok] = spread[i[ok]]
    return out, sp


def cell_records(key, cell, age):
    """Donor pixels → one record per (key, GAMI cell): (key, age, pixels). Counting records counts cells."""
    k2 = (np.asarray(key, np.int64) << 28) | np.asarray(cell, np.int64)
    u, first, cnt = np.unique(k2, return_index=True, return_counts=True)
    return u >> 28, np.asarray(age, np.int64)[first], cnt


def local_keys(grow, gcol, group, cls, tile, ncols):
    """Tile key (global tile row/col on the full 30 m grid) × group × AGB class."""
    t = (np.asarray(grow, np.int64) // tile) * (ncols // tile + 1) + np.asarray(gcol, np.int64) // tile
    return (t * len(GROUPS) + group) * N_CLS + cls


def regional_key(region, code, cls):
    return (np.asarray(region, np.int64) * MAX_CODE + code) * N_CLS + cls


def regional_keys(ser, greco, code, cls):
    """Keys of levels 3–5: SER × TFV × AGB class, GRECO × TFV × AGB class, TFV × AGB class."""
    return [regional_key(region, code, cls) for region in (ser, greco, 0)]


class Accumulator:
    """Running (key, age) → pixel counts for the regional levels (SER, GRECO, national)."""

    def __init__(self):
        self.parts: list[np.ndarray] = []
        self.counts: list[np.ndarray] = []

    def add(self, key, age):
        k = (np.asarray(key, np.int64) << AGE_BITS) | np.clip(np.asarray(age, np.int64), 0, (1 << AGE_BITS) - 1)
        u, c = np.unique(k, return_counts=True)
        self.parts.append(u)
        self.counts.append(c)
        if len(self.parts) > 16:
            self._merge()

    def _merge(self):
        if not self.parts:
            return
        k = np.concatenate(self.parts)
        c = np.concatenate(self.counts)
        u, inv = np.unique(k, return_inverse=True)
        self.parts, self.counts = [u], [np.bincount(inv.ravel(), weights=c).astype(np.int64)]

    def table(self):
        self._merge()
        if not self.parts:
            return median_table([], [], [])
        k, c = self.parts[0], self.counts[0]
        return median_table(k >> AGE_BITS, k & ((1 << AGE_BITS) - 1), c)


def cascade(fills, first=1):
    """First filled value over the levels, in order: ``fills`` = [(age, spread), ...] as from ``lookup``.
    Returns (age, level first.. or UNFILLED, spread of that level; −1 / UNFILLED / NaN where none)."""
    n = len(fills[0][0])
    age = np.full(n, -1, np.int64)
    lev = np.full(n, UNFILLED, np.int64)
    sp = np.full(n, np.nan)
    for li, (f, s) in enumerate(fills, first):
        take = (age < 0) & (f >= 0)
        age[take] = f[take]
        lev[take] = li
        sp[take] = s[take]
    return age, lev, sp
