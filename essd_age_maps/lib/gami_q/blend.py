"""GRECO-blended P50 curves per 30 m pixel, with the bookkeeping's blend rule.

Per pixel: S(t) = Σ_g w_g S_g(t) / Σ_g w_g over the GRECO layers g whose weight is ≥ ``min_permille``
(weights read as permille, 0–1000) and that have a curve for the pixel's TFV. A pixel with no such
layer uses the fallback TFV (100 broadleaf, 200 conifer) on the same weights.

Each curve is S(t) = a(1 − e^(−bt))^c + d·t: d = 0 for plain CR, d ≥ 0 for the CR + linear form
(curve_form ``cr_linear`` of essd_growth_curves), so the age map inverts the curve that was fitted.

Age is read on the bookkeeping's integer tables (kg/ha, ages 0..max_age, round(1000 · S)): the age of a
pixel is the largest integer t with q · S(t) ≤ AGB (kg/ha, rounded), as in the bookkeeping's
age-from-AGB search (S is non-decreasing since a, d ≥ 0). No cap: a pixel on the plateau is stopped by
the clamp of the relative AGB error, g(t) = Σ_g w_g (ε S_g(t) − t dS_g/dt) on the clamp curves
(g ≤ 0 ⇔ σ_t/t ≤ 1); t_max = the last age with g ≤ 0, i.e. the clamp applies only where g stays > 0 up to
max_age. With d > 0, g can dip above 0 at young ages and turn negative again at old ages (S' → d, AGB
identifies the age again): such a curve is not clamped (keeping the first
crossing instead would cut every older pixel of 45 CR + linear curves to t_max 4–52 yr at ε = 0.30). For plain CR,
g > 0 never ends once it starts, so the two rules agree. A curve with g ≤ 0 at max_age gets t_max = max_age.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from lib.curves import tfv_fallback

CHUNK = 2_000_000  # pixels per vectorised block (memory)
SEARCH_CHUNK = 200_000  # pixels per threaded block of the age search
_POOL = ThreadPoolExecutor(8)
FALLBACK_LUT = np.array([tfv_fallback(c) for c in range(512)], np.int64)  # TFV code → fallback TFV


def permille(ws: np.ndarray, min_permille: int) -> np.ndarray:
    """Raw weight values → uint16 permille, NaN / nodata / < min_permille → 0 (bookkeeping masking)."""
    w = np.asarray(ws, dtype=np.float64)
    w = np.where(np.isfinite(w) & (w > 0), np.rint(w), 0.0)
    w = np.minimum(w, np.iinfo(np.uint16).max).astype(np.uint16)
    w[w < min_permille] = 0
    return w


def _cr(t, a, b, c, d=0.0, slope=False):
    """a(1 − e^(−bt))^c + d·t, or its derivative a·b·c·e^(−bt)(1 − e^(−bt))^(c−1) + d."""
    e = np.exp(-b * t)
    return a * b * c * e * (1.0 - e) ** (c - 1.0) + d if slope else a * (1.0 - e) ** c + d * t


def _search(n, max_age, below):
    """Largest integer t in [0, max_age] with below(t) True for n items (below monotone, True at 0)."""
    lo = np.zeros(n, np.int64)
    hi = np.full(n, max_age, np.int64)
    while np.any(lo < hi):
        mid = (lo + hi + 1) // 2
        le = below(mid)
        lo = np.where(le, mid, lo)
        hi = np.where(le, hi, mid - 1)
    return lo


def _last_identifiable(g):
    """Per row of g (n, ages 0..max_age): last age with g ≤ 0 (max_age if g ≤ 0 there); g[:, 0] is 0."""
    ok = g <= 0
    return (g.shape[1] - 1 - ok[:, ::-1].argmax(1)).astype(np.int64)


class Curves:
    """CR tables for the codes that have a curve in some GRECO, flattened over (code, GRECO).

    ``params``: (A, B, C, D) arrays GRECO × TFV code, NaN where the TFV × GRECO pair has no curve
    (D = linear term, 0 for plain CR; a 3-tuple means D = 0).
    ``c_clamp``: c of the clamp curve (bootstrap median c), same shape. ``eps``: relative AGB error (0 = no clamp).
    A pair without a curve gets a = d = 0, b = c = 1 (S = dS/dt = 0): it only ever carries weight 0.
    ``age_max``: oldest age supported by the fit data (age_max_supported), same shape; NaN = unknown (no flag).
    """

    def __init__(self, params, c_clamp, max_age: int, eps: float, age_max=None):
        A, B, C = params[:3]
        D = params[3] if len(params) > 3 else np.where(np.isfinite(A), 0.0, np.nan)
        self.max_age, self.eps = int(max_age), float(eps)
        have = np.isfinite(A) & np.isfinite(B) & np.isfinite(C)
        self.codes = np.flatnonzero(have.any(0))
        self.lut = np.full(A.shape[1], -1, np.int64)
        self.lut[self.codes] = np.arange(len(self.codes))
        self.n_greco = A.shape[0]
        flat = lambda X, fill: np.where(have, X, fill)[:, self.codes].T.ravel()  # noqa: E731  (code, GRECO)
        self.have = have[:, self.codes].T
        have = have & np.isfinite(D)
        if np.any(np.where(have, D, 0.0) < 0):
            raise ValueError("negative linear term d: S(t) would not be monotone")
        self.a, self.b, self.c = flat(A, 0.0), flat(B, 1.0), flat(C, 1.0)
        self.d = flat(D, 0.0)
        am = np.full(A.shape, np.nan) if age_max is None else np.asarray(age_max, np.float64)
        self.amax = flat(np.where(np.isfinite(am), am, np.inf), np.inf)
        self.cc = flat(np.where(np.isfinite(c_clamp), c_clamp, C), 1.0)
        t = np.arange(self.max_age + 1, dtype=np.float64)
        p = lambda X: X[:, None]  # noqa: E731
        # integer stock tables (kg/ha) exactly as the bookkeeping builds them
        self.table = np.round(1000.0 * _cr(t, p(self.a), p(self.b), p(self.c), p(self.d))).ravel()
        # clamp: ε·S − t·dS/dt on the clamp curves (≤ 0 ⇔ σ_t/t ≤ 1); per-curve t_max
        a, b, cc, d = p(self.a), p(self.b), p(self.cc), p(self.d)
        with np.errstate(all="ignore"):
            g = self.eps * _cr(t, a, b, cc, d) - t * _cr(t, a, b, cc, d, slope=True)
        g[:, 0] = 0.0  # t = 0 is always identifiable (dS/dt may be infinite there when c < 1)
        g[~np.isfinite(g)] = 0.0  # 0 · ∞ at tiny t when c < 1: treat as identifiable, like t = 0
        self.clamp = g.ravel()
        self.tmax = self._tmax(np.arange(len(self.a))[:, None], np.ones((len(self.a), 1)))

    def _tmax(self, fi, wn):
        """t_max for blends (fi, wn) of flat curve indices and weights; max_age if ε ≤ 0.

        Blends are reduced to their unique (fi, wn) rows first (few per strip), then g is built on all ages."""
        if self.eps <= 0:
            return np.full(len(fi), self.max_age, np.int64)
        n_t = self.max_age + 1
        key = np.concatenate([fi.astype(np.float64), wn.astype(np.float64)], axis=1)
        u, inv = np.unique(key, axis=0, return_inverse=True)
        k = fi.shape[1]
        ufi, uwn = u[:, :k].astype(np.int64), u[:, k:]
        out = np.empty(len(u), np.int64)
        tt = np.arange(n_t)
        for s in range(0, len(u), max(1, CHUNK // n_t)):
            sl = slice(s, min(s + max(1, CHUNK // n_t), len(u)))
            g = (uwn[sl, :, None] * self.clamp[ufi[sl, :, None] * n_t + tt]).sum(1)
            out[sl] = _last_identifiable(g)
        return out[inv.ravel()]

    def pixels(self, code: np.ndarray, wperm: np.ndarray) -> "Pixels":
        """Blend weights of pixels with TFV ``code`` (n,) and permille weights ``wperm`` (GRECO, n)."""
        return Pixels(self, code, wperm)


class Pixels:
    """Compact per-pixel blend: the K largest usable layers as flat curve indices ``fi`` and weights ``wn``."""

    def __init__(self, cv: Curves, code, wperm):
        code = np.asarray(code, np.int64)
        ci = cv.lut[np.clip(code, 0, len(cv.lut) - 1)]
        w = self._usable(cv, ci, wperm)
        self.fallback = w.sum(0) == 0
        if self.fallback.any():
            ci[self.fallback] = cv.lut[FALLBACK_LUT[np.clip(code[self.fallback], 0, len(FALLBACK_LUT) - 1)]]
            w[:, self.fallback] = self._usable(cv, ci[self.fallback], wperm[:, self.fallback])
        tot = w.sum(0, dtype=np.float64)
        self.ok = tot > 0
        self.fallback &= self.ok
        k = max(1, int((w > 0).sum(0).max(initial=0)))
        li = np.argsort(-w, axis=0, kind="stable")[:k].T  # (n, K) usable layers, largest first
        self.wn = np.take_along_axis(w.T, li, axis=1) / np.where(self.ok, tot, 1.0)[:, None]
        self.fi = np.maximum(ci, 0)[:, None] * cv.n_greco + li  # flat (code, GRECO) curve index
        self.single = self.wn[:, 0] == 1.0
        self.cv = cv

    @staticmethod
    def _usable(cv, ci, wperm):
        """Permille weights (float32, exact) with layers lacking a curve for the pixel's code set to 0."""
        has = cv.have[np.maximum(ci, 0)].T & (ci >= 0)[None, :]
        return np.where(has, wperm, 0).astype(np.float32)

    def __len__(self):
        return len(self.fi)

    def _blocks(self):
        n = len(self)
        for s in range(0, n, CHUNK):
            yield slice(s, min(s + CHUNK, n))

    def _sum(self, s, x):
        """Σ_k wn · x over the K layers of the pixels of block s, NaN where the pixel has no curve."""
        return np.where(self.ok[s], (self.wn[s] * x).sum(1), np.nan)

    def stock(self, t):
        """Continuous blended P50 S(t) and dS/dt (Mg/ha, Mg/ha/yr) per pixel, linear term included;
        NaN where no curve."""
        t = np.broadcast_to(np.asarray(t, np.float64), (len(self),))
        S, D = np.empty(len(self)), np.empty(len(self))
        cv = self.cv
        for s in self._blocks():
            f, tt = self.fi[s], t[s, None]
            a, b, c, d = cv.a[f], cv.b[f], cv.c[f], cv.d[f]
            with np.errstate(all="ignore"):
                S[s] = self._sum(s, _cr(tt, a, b, c, d))
                D[s] = self._sum(s, _cr(tt, a, b, c, d, slope=True))
        return S, D

    def age_max(self):
        """Blended oldest supported age Σ w · age_max_supported (yr); +∞ where unknown or no curve."""
        out = np.empty(len(self))
        for s in self._blocks():
            v = self._sum(s, np.where(self.wn[s] > 0, self.cv.amax[self.fi[s]], 0.0))
            out[s] = np.where(np.isfinite(v), v, np.inf)
        return out

    def asymptote(self):
        """Blended asymptote Σ w a (Mg/ha); +∞ where a layer with weight > 0 has a linear term d > 0."""
        out = np.empty(len(self))
        for s in self._blocks():
            f = self.fi[s]
            lin = ((self.wn[s] > 0) & (self.cv.d[f] > 0)).any(1)
            out[s] = np.where(lin & self.ok[s], np.inf, self._sum(s, self.cv.a[f]))
        return out

    def age_floor(self, agb_kg, q):
        """Largest integer age with q · S(age) ≤ AGB (kg/ha), S on the bookkeeping's integer tables."""
        out = np.zeros(len(self), np.int64)
        tab, n_t = self.cv.table, self.cv.max_age + 1

        def block(s):  # numpy releases the GIL in the gathers: blocks run on threads
            base, wn, qq, y = self.fi[s] * n_t, self.wn[s], q[s], agb_kg[s]
            out[s] = _search(len(base), self.cv.max_age,
                             lambda t: qq * (wn * tab[base + t[:, None]]).sum(1) <= y)

        n = len(self)
        list(_POOL.map(block, [slice(i, min(i + SEARCH_CHUNK, n)) for i in range(0, n, SEARCH_CHUNK)]))
        return out

    def age_clamp(self):
        """t_max per pixel (σ_t/t ≤ 1 on the blended clamp curves): table lookup for one-layer pixels."""
        out = self.cv.tmax[self.fi[:, 0]]
        mixed = np.flatnonzero(~self.single)
        for s in range(0, len(mixed), CHUNK):
            i = mixed[s:s + CHUNK]
            out[i] = self.cv._tmax(self.fi[i], self.wn[i])
        return out
