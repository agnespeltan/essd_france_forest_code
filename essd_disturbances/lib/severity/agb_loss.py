"""Space-for-time AGB severity (median- and mean-based versions) with uncertainties."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

# Var(0.5*(q05+q50)) / (sigma^2/n) under normality
_AFTER_VARIANCE_FACTOR = 1.8128918299389918


def finite_sample_correction(n: np.ndarray) -> np.ndarray:
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        small = np.sqrt((n - 1) / (n - 3))
    return np.where(n >= 20, 1.0, np.where(n > 3, small, 2.0))


MIN_TILES_BOOT = 5  # fewer tiles → analytic SE × design effect


def _design_effect(boot_se, analytic_se, n_tiles, groups) -> np.ndarray:
    """Per-row design effect: median(boot / analytic SE) over rows with enough tiles, per group."""
    boot_se = np.asarray(boot_se, dtype=float)
    analytic_se = np.asarray(analytic_se, dtype=float)
    ok = (
        (np.asarray(n_tiles, dtype=float) >= MIN_TILES_BOOT)
        & np.isfinite(boot_se) & np.isfinite(analytic_se) & (analytic_se > 0)
    )
    ratio = np.where(ok, boot_se / np.where(analytic_se > 0, analytic_se, 1.0), np.nan)
    g = pd.Series(np.asarray(groups)).astype(str)
    med = pd.Series(ratio).groupby(g).transform("median").to_numpy(dtype=float)
    overall = float(np.nanmedian(ratio)) if np.isfinite(ratio).any() else 1.0
    med = np.where(np.isfinite(med), med, overall)
    return np.maximum(med, 1.0)


def _spatial_var(var_analytic, boot_se, n_tiles, groups) -> np.ndarray:
    """Bootstrap variance where there are enough tiles, else analytic × design effect²."""
    se_a = np.sqrt(np.maximum(var_analytic, 0.0))
    deff = _design_effect(boot_se, se_a, n_tiles, groups)
    use_boot = (np.asarray(n_tiles, dtype=float) >= MIN_TILES_BOOT) & np.isfinite(boot_se)
    return np.where(use_boot, np.asarray(boot_se, dtype=float) ** 2, var_analytic * deff**2)


# Analytic variance factors (× σ²/n, normal data) of the window statistics.
_Z05 = float(norm.ppf(0.05))
_VAR_Q05 = 0.05 * 0.95 / float(norm.pdf(_Z05)) ** 2  # Var(q05) / (σ²/n)
# Cov(q05, mean) = σ²/n for normal data (Bahadur representation)
_MID_MEAN_VARIANCE_FACTOR = 0.25 * (_VAR_Q05 + 1.0 + 2.0)

# stat -> (before column, after expression, before boot SE, after boot SE,
#          before analytic factor, after analytic factor)
SEVERITY_STATS = {
    "median_q05": ("q50", "mid_median", "boot_se_q50", "boot_se_mid", np.pi / 2.0, _AFTER_VARIANCE_FACTOR),
    "mean_q05": ("mean", "mid_mean", "boot_se_mean", "boot_se_mid_mean", 1.0, _MID_MEAN_VARIANCE_FACTOR),
    "mean": ("mean", "mean", "boot_se_mean", "boot_se_mean", 1.0, 1.0),
}
DEFAULT_SEVERITY_STAT = "mean_q05"
SEVERITY_VALUE_COLS = ("agb_lost", "agb_lost_error", "relative_agb_lost", "relative_agb_lost_error")


def stat_columns() -> list[str]:
    """``<value>_<stat>`` columns written for every severity statistic."""
    return [f"{c}_{st}" for st in SEVERITY_STATS for c in SEVERITY_VALUE_COLS]


def _col(df: pd.DataFrame, name: str) -> np.ndarray:
    if name not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[name], errors="coerce").to_numpy(dtype=float)


def _after_stat(df: pd.DataFrame, kind: str) -> np.ndarray:
    q05 = _col(df, "q05_after")
    if kind == "mid_median":
        return 0.5 * (q05 + _col(df, "q50_after"))
    if kind == "mid_mean":
        return 0.5 * (q05 + _col(df, "mean_after"))
    return _col(df, "mean_after")


def _severity_columns(df: pd.DataFrame, stat: str) -> dict[str, np.ndarray]:
    """Loss, SE, relative loss and relative SE for one severity statistic."""
    b_col, a_kind, b_boot, a_boot, f_b, f_a = SEVERITY_STATS[stat]
    before = _col(df, f"{b_col}_before")
    after = _after_stat(df, a_kind)
    std_b = _col(df, "std_before")
    std_a = _col(df, "std_after")
    n_b = _col(df, "n_before")
    n_a = _col(df, "n_after")

    loss_raw = before - after

    ok_n = (n_b >= 2) & (n_a >= 2) & np.isfinite(n_b) & np.isfinite(n_a)
    n_b_safe = np.where(ok_n, n_b, np.nan)
    n_a_safe = np.where(ok_n, n_a, np.nan)
    c_b = finite_sample_correction(np.where(ok_n, n_b, 20.0))
    c_a = finite_sample_correction(np.where(ok_n, n_a, 20.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        var_b = f_b * std_b**2 / n_b_safe * c_b**2
        var_a = f_a * std_a**2 / n_a_safe * c_a**2
    if f"{b_boot}_before" in df.columns and f"{a_boot}_after" in df.columns:
        groups = df["agent"] if "agent" in df.columns else np.zeros(len(df))
        var_b = _spatial_var(var_b, _col(df, f"{b_boot}_before"), _col(df, "n_tiles_before"), groups)
        var_a = _spatial_var(var_a, _col(df, f"{a_boot}_after"), _col(df, "n_tiles_after"), groups)
    se_ok = ok_n & np.isfinite(std_b) & np.isfinite(std_a) & np.isfinite(loss_raw)
    se = np.sqrt(np.maximum(var_b + var_a, 0.0))
    se = np.where(se_ok, se, np.nan)

    loss = np.where(np.isfinite(loss_raw) & (loss_raw > 0), loss_raw, 0.0)
    err = np.where(loss > 0, se, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where((loss > 0) & (before > 1e-10), 100.0 * loss_raw / before, 0.0)
        rel = np.clip(rel, 0.0, 100.0)
        ratio = np.divide(loss_raw, before, out=np.zeros_like(loss_raw), where=before > 1e-10)
        # Var(L/B) by the delta method with Cov(L, B) = Var(B): (se² − Var(B)(2r − r²)) / B²
        inside = se**2 - var_b * (2.0 * ratio - ratio**2)
        rel_err = np.where(
            (loss > 0) & (before > 1e-10) & np.isfinite(se),
            (100.0 / before) * np.sqrt(np.maximum(inside, 0.0)),
            0.0,
        )
    rel_err = np.clip(rel_err, 0.0, 100.0)
    return {
        "agb_lost": loss,
        "agb_lost_error": np.where(np.isfinite(err), err, 0.0),
        "relative_agb_lost": rel,
        "relative_agb_lost_error": rel_err,
    }


def assign_conservative_severity(df: pd.DataFrame, stat: str = DEFAULT_SEVERITY_STAT) -> pd.DataFrame:
    """Set agb_lost / relative_agb_lost (+ errors) from the before/after window statistics.

    Three statistics (``SEVERITY_STATS``), all written as ``<column>_<stat>``:
        median_q05: q50_before  − ½(q05_after + q50_after)   (v2.0.0)
        mean_q05:   mean_before − ½(q05_after + mean_after)  (default)
        mean:       mean_before − mean_after
    The ½(q05 + ·) term bounds regrowth in the 1–4-year-old after cohort; the mean
    versions are what a total (rate × severity × area) needs. ``stat`` picks the one copied
    to the published ``agb_lost`` columns; losses are floored at 0.

    SEs: when the spatial block-bootstrap columns are present (from 03), they replace the
    i.i.d.-pixel formulas; rows with fewer than ``MIN_TILES_BOOT`` tiles use the analytic
    SE × the median design effect of their agent.
    """
    if stat not in SEVERITY_STATS:
        raise ValueError(f"severity_stat must be one of {tuple(SEVERITY_STATS)}, got {stat!r}")
    out = df.copy()
    for st in SEVERITY_STATS:
        for c, v in _severity_columns(out, st).items():
            out[f"{c}_{st}"] = v
    for c in SEVERITY_VALUE_COLS:
        out[c] = out[f"{c}_{stat}"]
    out["severity_stat"] = stat
    return out


QUANTILE_COLS = ("q05", "q25", "q50", "q75", "q95", "mean", "std")
BOOT_COLS = ("boot_se_q50", "boot_se_mid", "boot_se_mean", "boot_se_mid_mean", "n_tiles")


def pair_before_after(
    before: pd.DataFrame,
    after: pd.DataFrame,
    keys: list[str],
    stat: str = DEFAULT_SEVERITY_STAT,
) -> pd.DataFrame:
    """Inner-join before/after tables and rename quantile columns with suffixes."""
    cols = QUANTILE_COLS + BOOT_COLS
    b = before.rename(columns={c: f"{c}_before" for c in cols if c in before.columns})
    a = after.rename(columns={c: f"{c}_after" for c in cols if c in after.columns})
    if "count" in before.columns:
        b = b.rename(columns={"count": "n_before"})
    if "count" in after.columns:
        a = a.rename(columns={"count": "n_after"})
    merged = b.merge(a, on=keys, how="inner")
    if "n_before" not in merged.columns:
        merged["n_before"] = np.nan
    if "n_after" not in merged.columns:
        merged["n_after"] = np.nan
    return assign_conservative_severity(merged, stat)
