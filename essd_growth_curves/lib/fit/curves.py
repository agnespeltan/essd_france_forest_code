"""Growth curve and its headline metrics (shared by fit, bootstrap, sensitivity, variance, figures).

    AGB(t) = a (1 − e^{−bt})^c + d·t        c > 0: Chapman–Richards (d = 0 for CR, d ≥ 0 for CR + linear)
    AGB(t) = a (1 + c e^{−bt}) + d·t        −1 ≤ c < 0: monomolecular with intercept AGB(0) = a (1 + c)
                                            (sensitivity family ``simple.curve_family: mono``;
                                            c = −1 is CR with c = 1). The sign of c picks the family.
    AGB(t) = a / (1 + c e^{−bt}) + d·t      logistic, c > 0 (sensitivity ``simple.curve_family: logistic``);
                                            not inferable from c: pass ``family="logistic"`` (curves
                                            CSV column ``curve_family``, read by ``row_family``).

Metrics, defined for both forms (same units as a):

    R30     AGB(30) / 30                    mean growth rate over the first 30 years
    AGB80   AGB(80)                         AGB at 80 yr (≈ the NFI ≥ 60-yr age class)
    t75     age at which AGB = 0.75 · AGB80 (yr; AGB is non-decreasing for a, d ≥ 0, b, c > 0).
            Not AGB80 / 2: RS curves rise too fast in their first 10–20 yr (AGB maps overestimate
            low biomass), which biases the half-time by ~10 yr; at 75 % the young part matters little.
"""

from __future__ import annotations

import numpy as np

METRICS = ("R30", "AGB80", "t75")
UNITS = {"R30": "MgC ha⁻¹ yr⁻¹", "AGB80": "MgC ha⁻¹", "t75": "yr"}
AGE_R = 30.0
AGE_REF = 80.0
T_FRAC = 0.75   # t75: age where AGB reaches T_FRAC · AGB80


FAMILIES = ("cr", "mono", "logistic")


def shape(t, b, c, family=None):
    """(1 − e^{−bt})^c for c > 0 (CR); 1 + c e^{−bt} for −1 ≤ c < 0 (monomolecular with intercept);
    1 / (1 + c e^{−bt}) when ``family == "logistic"``. ``family`` None / cr / mono: from the sign of c."""
    t = np.asarray(t, dtype=float)
    if family == "logistic":
        return 1.0 / (1.0 + c * np.exp(-b * t))
    if c < 0:
        return 1.0 + c * np.exp(-b * t)
    return (1.0 - np.exp(-b * t)) ** c


def agb(t, a, b, c, d=0.0, family=None):
    """a · shape(t; b, c) + d·t (see ``shape``)."""
    t = np.asarray(t, dtype=float)
    return a * shape(t, b, c, family) + d * t


def _valid(a, b, c, d, family=None) -> bool:
    v = np.array([a, b, c, d], dtype=float)
    c_ok = c > 0 if family == "logistic" else (c > 0 or -1.0 <= c < 0)
    return bool(np.isfinite(v).all() and a >= 0 and b > 0 and c_ok and d >= 0 and (a > 0 or d > 0))


def t75(a, b, c, d=0.0, family=None) -> float:
    """Age where the curve reaches T_FRAC (75 %) of its AGB(80) (bisection; the curve is monotone)."""
    if not _valid(a, b, c, d, family):
        return float("nan")
    target = T_FRAC * float(agb(AGE_REF, a, b, c, d, family))
    lo, hi = 0.0, AGE_REF
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if agb(mid, a, b, c, d, family) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def metrics(a, b, c, d=0.0, scale: float = 1.0, family=None) -> dict[str, float]:
    """R30, AGB80 (× ``scale``, e.g. the carbon fraction) and t75; NaN if parameters are invalid."""
    d = 0.0 if d is None or not np.isfinite(d) else float(d)
    if not _valid(a, b, c, d, family):
        return {m: float("nan") for m in METRICS}
    a, b, c = float(a), float(b), float(c)
    return {
        "R30": float(agb(AGE_R, a, b, c, d, family)) * scale / AGE_R,
        "AGB80": float(agb(AGE_REF, a, b, c, d, family)) * scale,
        "t75": t75(a, b, c, d, family),
    }


def row_params(row, q: str = "50") -> tuple[float, float, float, float]:
    """(a, b, c, d) of quantile ``q`` from a curves-CSV row (d = 0 when absent or NaN)."""
    get = row.get if hasattr(row, "get") else (lambda k, default=np.nan: getattr(row, k, default))
    d = get(f"d_{q}", 0.0)
    d = 0.0 if d is None or not np.isfinite(float(d)) else float(d)
    return float(get(f"a_{q}", np.nan)), float(get(f"b_{q}", np.nan)), float(get(f"c_{q}", np.nan)), d


def row_family(row) -> str | None:
    """``curve_family`` of a curves-CSV row (None when absent: CR / mono from the sign of c)."""
    get = row.get if hasattr(row, "get") else (lambda k, default=None: getattr(row, k, default))
    f = get("curve_family", None)
    return f if isinstance(f, str) and f in FAMILIES else None
