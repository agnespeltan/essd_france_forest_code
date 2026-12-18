"""Sampling SE of the stratum mean harvest ages."""

from __future__ import annotations

import numpy as np
import pandas as pd


def finite_sample_correction(n: np.ndarray | pd.Series) -> np.ndarray:
    """Small-sample inflation of the SE (as for the disturbance medians, without 1.253):
    1 for n ≥ 20, √((n−1)/(n−3)) for 3 < n < 20, 2 otherwise."""
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        small = np.sqrt((n - 1.0) / (n - 3.0))
    return np.where(n >= 20.0, 1.0, np.where(n > 3.0, small, 2.0))


def add_harvest_age_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Age table from 00 → ``mean_harvest_age``, its sampling SE, ``harvest_age_sd``,
    ``n_trees``, ``n_plots`` and the final/partial-cut columns.

    SE = plot-clustered SE (trees on a plot are not independent) × the finite-sample
    correction on the number of plots.
    """
    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    out = df.copy()
    out["mean_harvest_age"] = num("mean")
    out["n_trees"] = num("count")
    out["n_plots"] = num("n_plots")
    out["harvest_age_sd"] = num("std")
    out["mean_harvest_age_err"] = num("se_clustered").to_numpy() * finite_sample_correction(out["n_plots"])
    for col in ("share_final_cut", "mean_final_cut", "mean_partial_cut"):
        out[col] = num(col)
    return out
