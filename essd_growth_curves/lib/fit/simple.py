"""Growth-curve fit: stand-replacing EFDA + GAMI shifted by one Δ_G per TFV, through zero.

Per TFV × GRECO, quantiles τ = 0.25 / 0.5 / 0.75 with shared (b, c):

    cr         AGB_τ(t) = a_τ (1 − e^{−bt})^c                 a_τ non-decreasing in τ
    cr_linear  AGB_τ(t) = a_τ (1 − e^{−bt})^c + d_τ t         0 ≤ a_τ, 0 ≤ d_τ, both non-decreasing in τ

with b ∈ [b_min, 1] yr⁻¹ and c ∈ [c_min, c_max] (c_min = 1: no infinite initial growth rate;
c_max = 10: numerical, b and c trade off at large c).
EFDA ages are years since the stand-replacing event (no baseline, f = 0); GAMI ages are
shifted by Δ_G (``age_shifts`` table, column ``delta_g_column``); the tail trim acts on the
unshifted ages (``age_raw``).

``best`` fits both forms on every stratum and keeps CR + linear only where its AIC is lower than
CR's by more than ``best_daic`` (2); the row says which (``curve_form``, ``aic_cr``, ``aic_crl``).
``curve_family: mono`` (sensitivity) replaces (1 − e^{−bt})^c by 1 + c e^{−bt}, c ∈ [−1, −0.001]
(monomolecular, AGB(0) = a (1 + c) ≥ 0; c = −1 is CR with c = 1), in both forms; fitted by variable
projection; ``c_min`` / ``c_fixed`` do not apply. ``curve_family: logistic`` likewise uses
1 / (1 + c e^{−bt}), c ∈ [0.01, 10⁴] (AGB(0) = a / (1 + c)); rows carry ``curve_family``.
``c_fixed`` (e.g. 3, the Chapman–Richards exponent 1/(1 − m) with m = 0.67 used by Robinson et
al. 2025) fixes c instead of bounding it; every form is then fitted by variable projection.

Fallback: a stratum whose b sits on a bound (lower; also upper with ``fallback_b_hi``) takes the
(b, c) of its TFV, fitted on all its eligible strata together (shared b, c; own a, d per stratum),
and refits a (and d).

``cr`` per stratum uses ``fit_quantiles`` (multi-start least squares, with ``c_min``). The species
shape and ``cr_linear`` use variable projection: for given (b, c) the linear coefficients
are exact least squares (a_τ by isotonic regression across τ for ``cr``; (a_τ, d_τ) for ``cr_linear``
by one NNLS on their increments across τ, a_τ = Σ_{j≤τ} α_j, d_τ = Σ_{j≤τ} δ_j with α, δ ≥ 0, so the
quantile curves never cross: S_τ' − S_τ = Δa (1 − e^{−bt})^c + Δd t ≥ 0 at every age); (b, c) come
from a log grid refined by Nelder–Mead. Every
stratum's values are scaled by its own maximum, as in ``fit_quantiles``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, nnls

from lib.constants import FIT_QUANTILES
from lib.fit.chapman_richards import (
    _bounds_for_target,
    _metrics,
    b_min_setting,
    build_series,
    fit_quantiles,
    results_to_row,
    trim_settings,
)
from lib.fit.curves import metrics, shape
from lib.fit.preprocess import filter_tfv_greco

SIMPLE_FORMS = {
    "cr": "a(tau)*(1-exp(-b*age))**c  [simple: stand-replacing EFDA, species dG, c>=c_min, shared b,c; monotone a]",
    "cr_linear": "a(tau)*(1-exp(-b*age))**c + d(tau)*age  [simple: stand-replacing EFDA, species dG, c>=c_min; a,d>=0 non-decreasing in tau]",
    "best": "per stratum: cr_linear if AIC(cr_linear) < AIC(cr) - best_daic, else cr",
}
MONO_FORMS = {
    "cr": "a(tau)*(1+c*exp(-b*age))  [simple, mono family: -1<=c<0, shared b,c; monotone a]",
    "cr_linear": "a(tau)*(1+c*exp(-b*age)) + d(tau)*age  [simple, mono family: -1<=c<0; a,d>=0 non-decreasing in tau]",
}
LOGISTIC_FORMS = {
    "cr": "a(tau)/(1+c*exp(-b*age))  [simple, logistic family: c>0, shared b,c; monotone a]",
    "cr_linear": "a(tau)/(1+c*exp(-b*age)) + d(tau)*age  [simple, logistic family: c>0; a,d>=0 non-decreasing in tau]",
}
DEFAULT_SIMPLE: dict[str, Any] = {
    "curve_form": "cr",        # cr | cr_linear | best
    "best_daic": 2.0,          # best: CR + linear only when its AIC is lower by more than this
    "c_min": 1.0,
    "c_max": 10.0,             # upper bound on c (numerical: b and c trade off at large c)
    "curve_family": "cr",      # cr | mono: a (1 + c e^{−bt}), −1 ≤ c < 0 | logistic: a / (1 + c e^{−bt}) (sensitivity)
    "c_fixed": None,           # e.g. 3.0 (Robinson et al. 2025, m = 0.67): c fixed instead of c >= c_min
    "delta_g_column": "delta_G",  # delta_G | delta_G_q25 | delta_G_q75 | none
    "fallback": True,          # b on a bound → TFV shape
    "fallback_b_hi": True,     # include the upper bound B_HI (False: lower bound only)
}
B_HI = 1.0
C_HI = 10.0
MONO_C = (-1.0, -1e-3)   # c range of the mono family
LOGISTIC_C = (1e-2, 1e4)  # c range of the logistic family (AGB(0) = a / (1 + c))
N_GRID_B, N_GRID_C = 40, 30


def simple_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    return {**DEFAULT_SIMPLE, **(cfg.get("simple") or {})}


# ---------------------------------------------------------------------------- VP engine
def _isotonic(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted non-decreasing least-squares fit (pool adjacent violators)."""
    blocks = [[float(v[i]), float(w[i]), 1] for i in range(len(v))]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            m0, w0, n0 = blocks[i]
            m1, w1, n1 = blocks[i + 1]
            ww = w0 + w1
            blocks[i] = [(m0 * w0 + m1 * w1) / ww if ww > 0 else (m0 + m1) / 2, ww, n0 + n1]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return np.concatenate([[m] * n for m, _, n in blocks])


def _shape(x: np.ndarray, b: float, c: float, family: str | None = None) -> np.ndarray:
    return shape(x, b, c, family)


def _ordered_linear(series: list[dict[str, Any]], b: float, c: float, family: str | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """(a_τ, d_τ) ≥ 0 and non-decreasing in τ, jointly by least squares at fixed (b, c).

    Increments α_j, δ_j ≥ 0 over the series sorted by τ: series i uses a_i = Σ_{j≤i} α_j and
    d_i = Σ_{j≤i} δ_j, so the stacked design is block lower-triangular and one NNLS gives the
    exact constrained optimum. Returns (sse, a, d) in the input order of ``series``."""
    k = len(series)
    order = np.argsort([float(s["tau"]) for s in series], kind="stable")
    blocks, ys = [], []
    for rank, i in enumerate(order):
        s = series[i]
        f, x = _shape(s["x"], b, c, family), s["x"] / 100.0
        X = np.zeros((len(f), 2 * k))
        X[:, : rank + 1] = f[:, None]
        X[:, k: k + rank + 1] = x[:, None]
        blocks.append(X)
        ys.append(s["ys"])
    coef, r = nnls(np.vstack(blocks), np.concatenate(ys))
    a_sorted, d_sorted = np.cumsum(coef[:k]), np.cumsum(coef[k:]) / 100.0
    a, d = np.empty(k), np.empty(k)
    a[order], d[order] = a_sorted, d_sorted
    return float(r * r), a, d


def solve_linear(series: list[dict[str, Any]], b: float, c: float, linear: bool,
                 family: str | None = None) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact linear coefficients for fixed (b, c) on one stratum (values already scaled).

    Returns (sse, a per τ, d per τ)."""
    a = np.zeros(len(series))
    d = np.zeros(len(series))
    if linear:
        return _ordered_linear(series, b, c, family)
    w = np.zeros(len(series))
    for i, s in enumerate(series):
        f = _shape(s["x"], b, c, family)
        ff = float(f @ f)
        w[i] = ff
        a[i] = max(float(f @ s["ys"]) / ff, 0.0) if ff > 0 else 0.0
    a = _isotonic(a, w)
    sse = sum(float(np.sum((s["ys"] - a[i] * _shape(s["x"], b, c, family)) ** 2)) for i, s in enumerate(series))
    return float(sse), a, d


def fit_vp(
    strata: list[list[dict[str, Any]]],
    *,
    b_lo: float,
    c_lo: float,
    linear: bool,
    b_hi: float = B_HI,
    c_hi: float = C_HI,
    family: str | None = None,
) -> tuple[float, float, float]:
    """Shared (b, c) over one or several strata by variable projection. Returns (b, c, sse)."""
    for ser in strata:
        ys = max(s["ymax"] for s in ser)
        for s in ser:
            s["ys"] = s["y"] / ys

    def total(b: float, c: float) -> float:
        return sum(solve_linear(ser, b, c, linear, family)[0] for ser in strata)

    # c < 0 (mono family): search on log|c|, sign restored on evaluation.
    sgn = -1.0 if c_hi < 0 else 1.0
    m_lo, m_hi = sorted((abs(c_lo), abs(c_hi)))
    bg = np.exp(np.linspace(np.log(b_lo), np.log(b_hi), N_GRID_B))
    cg = sgn * np.exp(np.linspace(np.log(m_lo), np.log(m_hi), N_GRID_C if m_hi > m_lo else 1))
    best = (np.inf, bg[0], cg[0])
    for b in bg:
        for c in cg:
            v = total(b, c)
            if v < best[0]:
                best = (v, b, c)
    lo, hi = np.log([b_lo, m_lo]), np.log([b_hi, m_hi])

    def obj(z: np.ndarray) -> float:
        z = np.clip(z, lo, hi)
        return total(float(np.exp(z[0])), sgn * float(np.exp(z[1])))

    r = minimize(obj, np.log([best[1], abs(best[2])]), method="Nelder-Mead",
                 options={"xatol": 1e-7, "fatol": 1e-10, "maxiter": 2000})
    z = np.clip(r.x, lo, hi)
    b, c = float(np.exp(z[0])), sgn * float(np.exp(z[1]))
    sse = total(b, c)
    if best[0] < sse:  # never worse than the grid
        b, c, sse = float(best[1]), float(best[2]), float(best[0])
    return b, c, sse


def _vp_results(series: list[dict[str, Any]], b: float, c: float, linear: bool,
                family: str | None = None) -> dict[float, dict[str, Any]]:
    """Linear refit at fixed (b, c) on one stratum → results dict like ``fit_quantiles``,
    with ``d`` added."""
    ys = max(s["ymax"] for s in series)
    for s in series:
        s["ys"] = s["y"] / ys
    _, a, d = solve_linear(series, b, c, linear, family)
    out: dict[float, dict[str, Any]] = {}
    for i, s in enumerate(series):
        ai, di = float(a[i]) * ys, float(d[i]) * ys
        pred = ai * _shape(s["x"], b, c, family) + di * s["x"]
        out[float(s["tau"])] = {"params": (ai, b, c), "d": di, "family": family, "errors": (np.nan, np.nan, np.nan),
                                **_metrics(s["y"], pred)}
    return out


# ---------------------------------------------------------------------------- rows
def _curve(res: dict[str, Any], t: np.ndarray) -> np.ndarray:
    a, b, c = res["params"]
    return a * _shape(t, b, c, res.get("family")) + res.get("d", 0.0) * t


def _extra_columns(results: dict[float, dict[str, Any]], series: list[dict[str, Any]], linear: bool) -> dict[str, Any]:
    """d, curve values, metrics (R30, AGB80, t75), AIC and support flags added to the row."""
    row: dict[str, Any] = {}
    x_max = float(max(s["x"].max() for s in series))
    row["age_max_supported"] = x_max
    sse, n = 0.0, 0
    for s in series:
        res = results.get(float(s["tau"]))
        if res is None:
            continue
        sse += float(np.sum((s["y"] - _curve(res, s["x"])) ** 2))
        n += len(s["x"])
    k = 2 + len(series) * (2 if linear else 1)
    row["aic"] = n * np.log(max(sse, 1e-12) / n) + 2 * k if n else np.nan
    for tau in FIT_QUANTILES:
        sfx = str(int(100 * tau))
        res = results.get(float(tau))
        if res is None:
            continue
        d = float(res.get("d", 0.0))
        g = _curve(res, np.array([30.0, 80.0, x_max, 150.0, 200.0]))
        row[f"d_{sfx}"] = d
        row[f"AGB30_{sfx}"], row[f"AGB80_{sfx}"], row[f"AGB_xmax_{sfx}"] = g[0], g[1], g[2]
        row[f"AGB150_{sfx}"], row[f"AGB200_{sfx}"] = g[3], g[4]
        row[f"lin_share_xmax_{sfx}"] = d * x_max / g[2] if g[2] > 0 else np.nan
        for key, val in metrics(*res["params"], d, family=res.get("family")).items():  # R30, AGB80, t75 (dry Mg/ha, yr)
            row[f"{key}_{sfx}"] = val
    a50 = results.get(0.5, {}).get("params", (np.nan,))[0]
    d50 = float(results.get(0.5, {}).get("d", 0.0))
    # The data reach the plateau only if AGB at the oldest supported age is >= 90 % of a.
    row["asymptote_supported"] = bool(d50 == 0 and np.isfinite(a50) and row.get("AGB_xmax_50", 0) >= 0.9 * a50)
    return row


def fit_simple_tfv(
    df: pd.DataFrame,
    target: str,
    tfv: str,
    grecos: list[Any],
    cfg: dict[str, Any],
    shift_info: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Fit every GRECO of one TFV; the TFV shape is fitted once if needed."""
    st = simple_settings(cfg)
    form = str(st["curve_form"])
    if form not in SIMPLE_FORMS:
        raise ValueError(f"simple.curve_form must be one of {list(SIMPLE_FORMS)}, got {form!r}")
    linear = form == "cr_linear"
    c_min = float(st["c_min"])
    trim = trim_settings(cfg)
    b_min = b_min_setting(cfg)
    b_lo = float(b_min) if b_min is not None else _bounds_for_target(target)[0][1] / 10.0
    trim_on = "age_raw" if "age_raw" in df.columns else None

    data: dict[Any, tuple[pd.DataFrame, list[dict[str, Any]]]] = {}
    for gr in grecos:
        filtered = filter_tfv_greco(df, target, tfv, gr)
        if filtered.empty or int(filtered["total_age_points"].iloc[0]) < 3:
            continue
        series = build_series(filtered, target, FIT_QUANTILES, trim=trim, trim_on=trim_on)
        if len(series) < 2:
            continue
        data[gr] = (filtered, series)

    family = str(st["curve_family"])
    if family not in ("cr", "mono", "logistic"):
        raise ValueError(f"simple.curve_family must be cr, mono or logistic, got {family!r}")
    fam = "logistic" if family == "logistic" else None   # shape() reads cr / mono from the sign of c
    c_fixed = st.get("c_fixed") if family == "cr" else None
    if family == "mono":
        c_lo, c_hi = MONO_C
    elif family == "logistic":
        c_lo, c_hi = LOGISTIC_C
    else:
        c_lo, c_hi = (float(c_fixed), float(c_fixed)) if c_fixed is not None else (c_min, float(st["c_max"]))
    shapes: dict[bool, tuple[float, float]] = {}

    def fit_form(filtered: pd.DataFrame, series: list[dict[str, Any]], lin: bool) -> tuple[dict, str]:
        """One stratum, one form: stratum fit, or the TFV shape when b sits on its lower bound."""
        if lin or c_fixed is not None or family != "cr":
            b, c, _ = fit_vp([series], b_lo=b_lo, c_lo=c_lo, c_hi=c_hi, linear=lin, family=fam)
            results = _vp_results(series, b, c, lin, fam)
        else:
            results = fit_quantiles(filtered, target, FIT_QUANTILES, trim=trim, b_min=b_min,
                                    c_min=c_min, c_max=float(st["c_max"]), trim_on=trim_on)
            b = results[0.5]["params"][1] if 0.5 in results else np.nan
        on_bound = np.isfinite(b) and (b <= b_lo * 1.001 or (st["fallback_b_hi"] and b >= B_HI * 0.999))
        if results and st["fallback"] and on_bound:
            if lin not in shapes:
                sb, sc, _ = fit_vp([s for _, s in data.values()], b_lo=b_lo, c_lo=c_lo, c_hi=c_hi,
                                   linear=lin, family=fam)
                shapes[lin] = (sb, sc)
            return _vp_results(series, *shapes[lin], lin, fam), "species"
        return results, "stratum"

    rows: list[pd.DataFrame] = []
    for gr, (filtered, series) in data.items():
        aic: dict[str, float] = {}
        try:
            if form == "best":
                fits = {f: fit_form(filtered, series, f == "cr_linear") for f in ("cr", "cr_linear")}
                for f, (res, _) in fits.items():
                    aic[f] = _extra_columns(res, series, f == "cr_linear")["aic"] if res else np.nan
                use_crl = np.isfinite(aic["cr_linear"]) and (
                    not np.isfinite(aic["cr"]) or aic["cr_linear"] < aic["cr"] - float(st["best_daic"]))
                chosen = "cr_linear" if use_crl else "cr"
                results, source = fits[chosen]
            else:
                chosen = form
                results, source = fit_form(filtered, series, linear)
        except Exception as exc:  # noqa: BLE001 - keep the pool alive
            print(f"Fit failed for TFV={tfv} GRECO={gr}: {exc}")
            continue
        if not results:
            continue
        linear_row = chosen == "cr_linear"
        meta = {
            "TFV": str(tfv), "greco": gr,
            "total_data_points": int(filtered["total_data_points"].iloc[0]),
            "total_age_points": int(filtered["total_age_points"].iloc[0]),
            "EFDA_data_points": int(filtered["EFDA_data_points"].iloc[0]),
            "EFDA_age_points": int(filtered["EFDA_age_points"].iloc[0]),
            "form": {"cr": SIMPLE_FORMS, "mono": MONO_FORMS, "logistic": LOGISTIC_FORMS}[family][chosen], "target": target, "curve_form": chosen,
            "form_rule": form, "curve_family": family, "c_fixed": np.nan if c_fixed is None else float(c_fixed),
            "shape_source": source, "delta_g_column": st["delta_g_column"],
            **(shift_info or {}),
        }
        row = results_to_row(results, meta, FIT_QUANTILES)
        for key, val in _extra_columns(results, series, linear_row).items():
            row[key] = val
        if aic:
            row["aic_cr"], row["aic_crl"] = aic["cr"], aic["cr_linear"]
        rows.append(row)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
