"""Chapman–Richards helpers and derived growth metrics."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from lib.figures.constants import RS_CARBON
from lib.fit.curves import agb, metrics
from lib.sensitivity.metrics import series_metrics


def chapman_richards(x, a, b, c, d=0.0):
    """RS curve: a*(1-exp(-b*x))**c + d*x (dry Mg/ha; d = 0 for CR, d >= 0 for CR + linear)."""
    return agb(x, a, b, c, d)


def cr_nfi(x, a, b, c):
    """NFI / display CR in MgC/ha: a*(1-exp(-b*x))**c."""
    return a * (1.0 - np.exp(-b * x)) ** c


def cr_robinson(x, a, b, k):
    """Cook-Patton / Robinson et al. form (MgC/ha)."""
    return a * (1.0 - b * np.exp(-k * x)) ** (1.0 / (1.0 - 1.0 / 3.0))


def param_d(row, q: str) -> float:
    """Return d_q if present, else 0 (new pipeline has no d)."""
    col = f"d_{q}"
    if col in row.index and np.isfinite(row.get(col, np.nan)):
        return float(row[col])
    return 0.0


def _keys(m: dict[str, float]) -> dict[str, float] | None:
    if not np.isfinite(m["AGB80"]):
        return None
    return {"agb80": m["AGB80"], "r30": m["R30"], "t75": m["t75"]}


def rs_metrics(a, b, c, d=0.0, carbon: float = RS_CARBON) -> dict | None:
    """R30, AGB80 (MgC) and t75 of an RS curve (dry Mg/ha parameters)."""
    if not np.all(np.isfinite(np.asarray([a, b, c, d], dtype=float))):
        return None
    return _keys(metrics(a, b, c, d, scale=carbon))


def nfi_metrics(a, b, c) -> dict | None:
    """Same metrics for an NFI CR curve (already MgC/ha)."""
    if not np.all(np.isfinite(np.asarray([a, b, c], dtype=float))):
        return None
    return _keys(metrics(a, b, c, 0.0))


def robinson_metrics(a, b, k) -> dict | None:
    """Same metrics for a Robinson et al. curve (MgC/ha), computed on the curve."""
    if not np.all(np.isfinite(np.asarray([a, b, k], dtype=float))) or k <= 0:
        return None
    t = np.arange(0.0, 200.01, 0.1)
    return _keys(series_metrics(t, cr_robinson(t, a, b, k)))


def fit_cr3(ages, values, p0=None):
    """3-param CR fit; returns (a,b,c) or None."""
    ages = np.asarray(ages, dtype=float)
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(ages) & np.isfinite(values) & (ages >= 0)
    ages, values = ages[ok], values[ok]
    if len(ages) < 3:
        return None
    vmax = float(np.nanmax(values))
    a_max = max(1.5 * vmax, 1.0)
    if p0 is None:
        p0 = (min(max(vmax * 1.1, 1.0), a_max), 0.05, 1.5)
    else:
        p0 = (float(np.clip(p0[0], 0.0, a_max)), float(p0[1]), float(p0[2]))
    try:
        popt, _ = curve_fit(
            cr_nfi,
            ages,
            values,
            p0=p0,
            bounds=([0, 1e-6, 0.01], [a_max, 1.0, 10]),
            maxfev=10000,
        )
        return popt
    except Exception:
        return None


def area_weighted_mean_std(vals, weights):
    vals = np.asarray(vals, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if len(weights) != len(vals):
        weights = np.ones(len(vals), dtype=float)
    ok = np.isfinite(vals)
    vals, weights = vals[ok], weights[ok]
    if len(vals) == 0:
        return float("nan"), 0.0
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 0.0)
    if weights.sum() <= 0:
        weights = np.ones(len(vals), dtype=float)
    if len(vals) == 1:
        return float(vals[0]), 0.0
    wsum = float(weights.sum())
    mu = float(np.average(vals, weights=weights))
    w2 = float(np.sum(weights**2))
    denom = wsum - (w2 / wsum)
    if denom <= 0:
        return mu, 0.0
    var = float(np.sum(weights * (vals - mu) ** 2) / denom)
    return mu, float(np.sqrt(max(var, 0.0)))
