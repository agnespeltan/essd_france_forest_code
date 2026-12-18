"""Score a set of curves against the NFI age-class means (validation only).

For each NFI unit (species TFV, or GRECO) the RS curve is the area-weighted mean of the fitted
median curves (gap-filled rows excluded) of that unit, in MgC ha⁻¹. Metrics on both sides:

  R30     AGB(30) / 30            NFI: linear interpolation between class centres, through (0, 0)
  AGB80   AGB(80)                 NFI: the ≥ 60-yr class (placed at 80 yr)
  t75     age reaching 0.75 AGB80 NFI: same interpolation

plus the AGB-trajectory RMSE / bias at the NFI class centres.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lib.fit.curves import METRICS, T_FRAC, agb, row_family, row_params
from lib.sensitivity.nfi import CARBON

T = np.arange(0.0, 200.01, 0.1)


def _first_reach(x: np.ndarray, y: np.ndarray, level: float) -> float:
    ym = np.maximum.accumulate(y)
    return float(np.interp(level, ym, x)) if np.isfinite(level) and ym[-1] >= level else float("nan")


def series_metrics(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """R30, AGB80, t75 of an AGB series on ages ``x`` (linear interpolation)."""
    y80 = float(np.interp(80.0, x, y))
    return {"R30": float(np.interp(30.0, x, y)) / 30.0, "AGB80": y80, "t75": _first_reach(x, y, T_FRAC * y80)}


def nfi_metrics(ages: np.ndarray, agb_c: np.ndarray) -> dict[str, float]:
    order = np.argsort(ages)
    return series_metrics(np.r_[0.0, ages[order]], np.r_[0.0, agb_c[order]])


def fitted(curves: pd.DataFrame, area: pd.DataFrame) -> pd.DataFrame:
    """Fitted strata (gap_filled == 0) with their area (strata without one: median area)."""
    cur = curves.loc[curves["gap_filled"] == 0].copy()
    cur["TFV"] = cur["TFV"].astype(str)
    cur["greco"] = cur["greco"].astype(str)
    cur = cur.merge(area.groupby(["greco", "TFV"], as_index=False)["area"].sum(), on=["greco", "TFV"], how="left")
    cur["area"] = cur["area"].fillna(cur["area"].median() if cur["area"].notna().any() else 1.0)
    return cur


def mixture(sub: pd.DataFrame, t: np.ndarray = T) -> np.ndarray:
    """Area-weighted mean median curve (MgC ha⁻¹) of the strata in ``sub``."""
    ys = np.vstack([agb(t, *row_params(r), family=row_family(r)) * CARBON for r in sub.to_dict("records")])
    return np.average(ys, axis=0, weights=sub["area"].to_numpy(float))


def unit_pairs(curves: pd.DataFrame, nfi_g: pd.DataFrame, nfi_s: pd.DataFrame, area: pd.DataFrame) -> pd.DataFrame:
    """One row per unit (species / GRECO) × metric (R30, AGB80, t75, and AGB at each NFI class)."""
    cur = fitted(curves, area)
    rows = []
    for level, nfi, key, col in (("species", nfi_s, "TFV", "TFV"), ("greco", nfi_g, "GRECO", "greco")):
        for unit, g in nfi.groupby(key):
            unit = str(int(unit)) if level == "species" else str(unit)
            sub = cur.loc[cur[col] == unit]
            if sub.empty:
                continue
            y = mixture(sub)
            ages, obs = g["age"].to_numpy(float), g["agbd"].to_numpy(float)
            nm, rm = nfi_metrics(ages, obs), series_metrics(T, y)
            w = float(sub["area"].sum())
            for m in METRICS:
                rows.append({"level": level, "unit": unit, "metric": m, "nfi": nm[m], "rs": rm[m], "weight": w})
            for a, o in zip(ages, obs):
                rows.append({"level": level, "unit": unit, "metric": f"AGB@{a:g}", "nfi": o,
                             "rs": float(np.interp(a, T, y)), "weight": w})
    return pd.DataFrame(rows)


def _err(sub: pd.DataFrame) -> dict[str, float]:
    sub = sub.loc[np.isfinite(sub["nfi"]) & np.isfinite(sub["rs"])]
    if sub.empty:
        return {"rmse": np.nan, "bias": np.nan, "n": 0}
    e = sub["rs"].to_numpy(float) - sub["nfi"].to_numpy(float)
    return {"rmse": float(np.sqrt(np.mean(e**2))), "bias": float(np.mean(e)), "n": int(len(e))}


def score(curves: pd.DataFrame, pairs: pd.DataFrame) -> dict[str, float]:
    """Summary of one run: fitted strata, forms, national values (GRECO area-weighted), errors vs NFI."""
    fit = curves.loc[curves["gap_filled"] == 0]
    out: dict[str, float] = {"n_fitted": int(len(fit)), "n_curves": int(len(curves))}
    if "curve_form" in fit.columns:
        out["n_cr"] = int((fit["curve_form"] == "cr").sum())
        out["n_crl"] = int((fit["curve_form"] == "cr_linear").sum())
    for m in METRICS:
        g = pairs.loc[(pairs["level"] == "greco") & (pairs["metric"] == m)]
        g = g.loc[np.isfinite(g["nfi"]) & np.isfinite(g["rs"])]
        for side in ("rs", "nfi"):
            out[f"national_{m}_{side}"] = float(np.average(g[side], weights=g["weight"])) if len(g) else np.nan
        for level in ("species", "greco"):
            e = _err(pairs.loc[(pairs["level"] == level) & (pairs["metric"] == m)])
            out[f"{level}_{m}_rmse"], out[f"{level}_{m}_bias"] = e["rmse"], e["bias"]
    for level in ("species", "greco"):
        e = _err(pairs.loc[(pairs["level"] == level) & pairs["metric"].str.startswith("AGB@")])
        out[f"{level}_agb_rmse"], out[f"{level}_agb_bias"] = e["rmse"], e["bias"]
    return out


def stratum_change(curves: pd.DataFrame, central: pd.DataFrame) -> dict[str, float]:
    """Median relative change (%) per stratum of each metric vs the central run (strata fitted in both)."""
    cols = [f"{m}_50" for m in METRICS]
    key = ["TFV", "greco"]
    a = central.loc[central["gap_filled"] == 0, key + cols].astype({"TFV": str, "greco": str})
    b = curves.loc[curves["gap_filled"] == 0, key + cols].astype({"TFV": str, "greco": str})
    m = a.merge(b, on=key, suffixes=("_c", "_r"))
    return {f"stratum_{c[:-3]}_dpct_median": float(np.nanmedian(100.0 * (m[c + "_r"] - m[c + "_c"]) / m[c + "_c"]))
            if len(m) else np.nan for c in cols}
