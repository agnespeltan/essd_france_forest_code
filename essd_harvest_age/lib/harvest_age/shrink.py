"""Shrink TFV×SER mean harvest ages toward their TFV×GRECO mean (empirical Bayes).

A SER stratum often holds few cored harvested trees (median 19), so part of its difference
from the GRECO mean is sampling noise. Each SER mean m_s (sampling SE s_s) is combined with
the GRECO mean m_G (SE s_G):

    w   = τ² / (τ² + s_s²)
    m̂   = w · m_s + (1 − w) · m_G
    SE² = w · s_s² + (1 − w)² · s_G²

τ is the true between-SER SD of a TFV within a GRECO. It grows with stand age, so it is
modelled as τ = cv · m_G, with one cv estimated by moments from leave-one-SER-out contrasts:
cv² = mean[(m_s − m_G,−s)² − s_s² − s²_G,−s] / mean[m²_G,−s] (floored at 0), where m_G,−s is
the GRECO mean without that SER's trees.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lib.strata import greco_of_ser


def _leave_out(n_all, m_all, s_all, n_out, m_out, s_out):
    """n, mean and SD of a sample after removing a sub-sample (exact pooled moments)."""
    n = n_all - n_out
    with np.errstate(divide="ignore", invalid="ignore"):
        m = (n_all * m_all - n_out * m_out) / n
        ss = ((n_all - 1) * s_all**2 + n_all * m_all**2) - ((n_out - 1) * s_out**2 + n_out * m_out**2)
        var = (ss - n * m**2) / (n - 1)
    return n, m, np.sqrt(np.maximum(var, 0.0))


def leave_out_contrasts(ser: pd.DataFrame, donor: pd.DataFrame, keys: list[str],
                        min_count: int) -> pd.DataFrame:
    """Each SER stratum with > ``min_count`` trees, next to its donor stratum (matched on
    ``keys``: ``["TFV", "GRECO"]`` or ``["TFV"]``) recomputed without that SER's trees:
    ``lo_n``, ``lo_mean``, ``lo_se`` (s/√n). Donors left with ≤ ``min_count`` trees are dropped.
    """
    s = ser.loc[ser["count"] > min_count].assign(GRECO=lambda d: greco_of_ser(d["ser"]))
    d = s.merge(donor[keys + ["count", "mean", "std"]]
                .rename(columns={"count": "d_n", "mean": "d_mean", "std": "d_std"}), on=keys)
    n, m, sd = _leave_out(d["d_n"], d["d_mean"], d["d_std"], d["count"], d["mean"], d["std"])
    d["lo_n"], d["lo_mean"] = n, m
    with np.errstate(divide="ignore", invalid="ignore"):
        d["lo_se"] = sd / np.sqrt(n)
    return d.loc[d["lo_n"] > min_count].drop(columns=["d_n", "d_mean", "d_std"])


def estimate_cv(ser: pd.DataFrame, greco: pd.DataFrame, min_count: int) -> float:
    """Relative between-SER SD (τ / GRECO mean), moments over leave-one-SER-out contrasts."""
    d = leave_out_contrasts(ser, greco, ["TFV", "GRECO"], min_count)
    num = np.mean((d["mean"] - d["lo_mean"]) ** 2 - d["mean_harvest_age_err"] ** 2 - d["lo_se"] ** 2)
    return float(np.sqrt(max(num, 0.0) / np.mean(d["lo_mean"] ** 2)))


def shrink_ser_to_greco(ser: pd.DataFrame, greco: pd.DataFrame, cv: float) -> pd.DataFrame:
    """SER table with shrunk ``mean_harvest_age`` / ``mean_harvest_age_err``.

    Adds ``mean_harvest_age_raw`` / ``mean_harvest_age_err_raw`` (unshrunk) and
    ``harvest_age_shrink_weight`` (w; 1 = SER value kept, also when no GRECO donor exists).
    """
    g = greco[["TFV", "GRECO", "mean_harvest_age", "mean_harvest_age_err"]].rename(
        columns={"GRECO": "_greco", "mean_harvest_age": "_mg", "mean_harvest_age_err": "_sg"})
    out = ser.assign(_greco=greco_of_ser(ser["ser"])).merge(g, on=["TFV", "_greco"], how="left")
    m, s = out["mean_harvest_age"], out["mean_harvest_age_err"]
    tau2 = (cv * out["_mg"]) ** 2
    w = (tau2 / (tau2 + s**2)).where(out["_mg"].notna() & s.notna(), 1.0)
    out["mean_harvest_age_raw"], out["mean_harvest_age_err_raw"] = m, s
    out["harvest_age_shrink_weight"] = w
    out["mean_harvest_age"] = w * m + (1 - w) * out["_mg"].fillna(m)
    out["mean_harvest_age_err"] = np.sqrt(w * s**2 + (1 - w) ** 2 * out["_sg"].fillna(0.0) ** 2)
    return out.drop(columns=["_greco", "_mg", "_sg"])

