"""2020 disturbance levels: one rule shared by the trends output (02), the figures and 07 (η²).

Imports only ``lib.constants`` (a leaf module), so anything can import it without cycles.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lib.constants import AGENT_MAP_STRING

YEAR_REF = 2020  # year the levels are reported for
PATCH_PIXEL_AREA_HA = 0.09  # 30 m pixel
LEVEL_TOL = 1e-12  # float noise on the fitted 2020 level

# How the 2020 level is chosen (config ``level_mode``):
#   "sen_line"          — the Sen line at 2020 for every series with a trend fit
#                         (>= min_years disturbed years); significance only labels the trend.
#                         No jump at p = 0.05, and FDR / test choice do not move levels.
#   "significant_line"  — the Sen line only where the trend is significant, else the
#                         period mean / median (the v2.0.0 rule; kept for comparison).
#   "period_mean"       — always the period level (mean rate, median patch size over
#                         year_start–year_end). For episodic disturbance with no significant
#                         trend, the expected annual rate is best estimated by the period mean.
#                         Slopes are still reported where significant (labelling only).
# ``level_mode`` is one of these names (all agents) or a mapping agent -> name.
LEVEL_MODES = ("sen_line", "significant_line", "period_mean")
DEFAULT_LEVEL_MODE = {"harvest": "sen_line", "natural": "period_mean"}




def normalize_level_mode(level_mode) -> str | dict[str, str]:
    """Config value -> a mode name or a {agent: mode} dict, checked against LEVEL_MODES."""
    if level_mode is None:
        level_mode = DEFAULT_LEVEL_MODE
    if isinstance(level_mode, dict):
        modes = {str(k).lower(): str(v) for k, v in level_mode.items()}
    else:
        modes = {"_all": str(level_mode)}
    for m in modes.values():
        if m not in LEVEL_MODES:
            raise ValueError(f"level_mode must be one of {LEVEL_MODES}, got {m!r}")
    return modes["_all"] if "_all" in modes else modes


def level_mode_label(level_mode) -> str:
    """Short text for the ``level_mode`` column / logs, e.g. 'harvest=sen_line;natural=period_mean'."""
    m = normalize_level_mode(level_mode)
    return m if isinstance(m, str) else ";".join(f"{k}={v}" for k, v in sorted(m.items()))


def mode_for_agent(level_mode, agent: str) -> str:
    """Level mode used for one agent ("natural", "harvest", or an alias)."""
    return str(_row_modes(level_mode, 1, [agent])[0])


def level_basis(level_mode, agent: str, metric: str, year_start: int, year_end: int) -> str:
    """What a published level is, for figure titles and the national table.

    ``period_mean`` → "<start>–<end> mean" (rate) or "median" (fragment size); otherwise
    the trend-based estimate for YEAR_REF: "2020, Sen line" / "2020, significant line".
    """
    mode = mode_for_agent(level_mode, agent)
    if mode == "period_mean":
        stat = "mean" if metric == "disturbance_rate" else "median"
        return f"{int(year_start)}–{int(year_end)} {stat}"
    return f"{YEAR_REF}, {'Sen line' if mode == 'sen_line' else 'significant line'}"


def _row_modes(level_mode, n: int, agent=None) -> np.ndarray:
    """Mode name per row: the single mode, or the agent's entry of a per-agent mapping."""
    m = normalize_level_mode(level_mode)
    if isinstance(m, str):
        return np.full(n, m, dtype=object)
    if agent is None:
        raise ValueError("a per-agent level_mode needs the agent column")
    a = pd.Series(agent).astype(str).str.lower().replace(AGENT_MAP_STRING).to_numpy()
    missing = sorted(set(a) - set(m))
    if missing:
        raise ValueError(f"level_mode has no entry for agent(s) {missing}")
    return np.array([m[x] for x in a], dtype=object)


def _as_float(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def _significant(trend) -> np.ndarray:
    return pd.Series(trend).astype(str).to_numpy() != "no trend"


def _kept(trend, fitted: np.ndarray, invalid_below: float,
          level_mode=DEFAULT_LEVEL_MODE, agent=None) -> np.ndarray:
    """Rows whose fitted 2020 line is used.

    ``sen_line``: any row with a finite fitted line (a trend fit exists) and a physical
    2020 value. ``significant_line``: the same, restricted to significant trends.
    ``period_mean``: none. A per-agent mapping applies each agent's rule to its rows.
    ``LEVEL_TOL`` absorbs float noise, so a line that reaches the floor exactly (e.g. a
    rate of 0 in 2020) is kept whether it is computed in memory or re-read from CSV.
    """
    modes = _row_modes(level_mode, len(fitted), agent)
    ok = np.isfinite(fitted) & (fitted >= invalid_below - LEVEL_TOL)
    ok &= (modes != "significant_line") | _significant(trend)
    ok &= modes != "period_mean"
    return ok


def _fitted_or_fallback(
    trend,
    intercept,
    slope,
    intercept_se,
    slope_se,
    median,
    median_se,
    x_mean,
    *,
    year_start: int,
    invalid_below: float,
    fallback_floor: float,
    level_mode=DEFAULT_LEVEL_MODE,
    agent=None,
):
    """2020 level from intercept + (YEAR_REF − year_start)·slope, or the fallback level.

    The fitted line is kept (see ``_kept`` / ``level_mode``) when its 2020 value is
    >= ``invalid_below``; otherwise the level is ``median`` (floored) with SE ``median_se``.
    The point slope is the Sen slope where the line is kept and 0 elsewhere, so the
    aggregated trend uses exactly the lines behind the levels; the slope SE stays the
    regression SE (0 where there is no fit).

    ``x_mean`` is the mean of the fitted years (years since ``year_start``; column
    ``x_mean_<metric>`` of the trends table). The intercept and slope errors are correlated,
    Cov(a, b) = −x_mean·σ_b², so with dt = YEAR_REF − year_start, on kept rows:
        Var(level)        = σ_a² + dt²·σ_b² − 2·dt·x_mean·σ_b²   (= mse/n + (dt − x_mean)²·σ_b²)
        Cov(level, slope) = (dt − x_mean)·σ_b²
    ``period_mean`` rows take the period level; their point slope is the Sen slope where
    the trend is significant (labelling, e.g. trend maps) and 0 elsewhere, with no
    level–slope covariance (the period mean is uncorrelated with the slope).
    Returns (level, level_se, slope, slope_se, cov). Shared by 02 (add_2020_levels),
    the figures and 07.
    """
    dt = float(YEAR_REF - year_start)
    a = _as_float(intercept)
    b = _as_float(slope)
    sa = _as_float(intercept_se)
    sb = np.maximum(np.nan_to_num(_as_float(slope_se), nan=0.0), 0.0)  # no fit → 0
    xm = _as_float(x_mean)
    med = _as_float(median)
    sm = np.maximum(_as_float(median_se), 0.0)
    fitted = a + b * dt
    keep = _kept(trend, fitted, invalid_below, level_mode, agent)
    period_rows = _row_modes(level_mode, len(fitted), agent) == "period_mean"
    period_slope = period_rows & _significant(trend) & np.isfinite(b)
    if (keep & ~np.isfinite(xm)).any():
        raise ValueError(
            "x_mean missing on rows whose fitted line is used: re-run 02_fit_trends.py"
        )
    fitted_var = sa**2 + (dt**2 - 2.0 * dt * xm) * sb**2
    fitted_se = np.sqrt(np.maximum(fitted_var, 0.0))
    fallback = np.where(np.isfinite(med), med, fallback_floor)
    fallback = np.maximum(fallback, fallback_floor)
    level = np.where(keep, fitted, fallback)
    level_se = np.maximum(np.where(keep, fitted_se, sm), 0.0)
    slope_hat = np.where(keep | period_slope, b, 0.0)
    cov = np.where(keep, (dt - xm) * sb**2, 0.0)
    return level, level_se, slope_hat, sb, cov


def x_mean_column(df: pd.DataFrame, metric: str) -> pd.Series:
    """``x_mean_<metric>`` from the trends table, or a clear error for tables built before it."""
    col = f"x_mean_{metric}"
    if col not in df.columns:
        raise KeyError(f"{col} not in the trends table: re-run 02_fit_trends.py")
    return df[col]


# metric -> (fallback level column, its SE column, floor in the metric's units, unit factor)
LEVEL_METRICS = {
    "disturbance_rate": ("mean_disturbance_rate", "mean_std_disturbance_rate", 0.0, 1.0),
    "mean_patch_size": ("median_mean_patch_size", "median_std_mean_patch_size", 1.0, PATCH_PIXEL_AREA_HA),
}


def add_2020_levels(
    df: pd.DataFrame,
    *,
    year_start: int,
    min_years: int,
    level_mode=DEFAULT_LEVEL_MODE,
) -> pd.DataFrame:
    """Add the published 2020 columns to the trends table.

    For each metric in ``LEVEL_METRICS``:
      ``<metric>_2020`` / ``<metric>_2020_error``: trend-based level and SE in YEAR_REF
      (rate as a fraction per year, patch size in ha);
      ``<metric>_2020_line`` / ``<metric>_2020_line_error``: the ``sen_line`` value for
      every row (sensitivity column, whatever ``level_mode`` is);
      ``<metric>_period`` / ``<metric>_period_error``: the period summary over
      year_start–year_end (mean rate; median patch size over disturbed years), i.e. not
      referenced to 2020;
      ``slope_type_<metric>``:
        ``significant``     line used, significant trend (after FDR);
        ``nonsignificant``  line used, trend not significant (``sen_line`` mode only);
        ``zero``            ≥ min_years years, not significant, period level used
                            (``significant_line`` mode only);
        ``period``          ≥ min_years years, period level by rule (``period_mean``);
                            the trend label stays in ``trend_<metric>``;
        ``floored``         line fitted but its 2020 value is below the floor (negative
                            rate, < 1 pixel), so the period level is used; flagged apart
                            from non-significant trends;
        ``null``            1 .. min_years−1 years with disturbance, period level;
        ``none``            never disturbed.
    """
    out = df.copy()
    agent = out["agent"] if "agent" in out.columns else None
    modes = _row_modes(level_mode, len(out), agent)
    npos = pd.to_numeric(out["n_years_positive"], errors="coerce").fillna(0).to_numpy()
    dt = float(YEAR_REF - year_start)
    for metric, (level_col, se_col, floor, unit) in LEVEL_METRICS.items():
        trend = out[f"trend_{metric}"]
        level, level_se, *_ = _fitted_or_fallback(
            trend, out[f"intercept_{metric}"], out[f"slope_{metric}"],
            out[f"intercept_std_{metric}"], out[f"slope_std_{metric}"],
            out[level_col], out[se_col], x_mean_column(out, metric),
            year_start=year_start, invalid_below=floor, fallback_floor=floor,
            level_mode=level_mode, agent=agent,
        )
        line, line_se, *_ = _fitted_or_fallback(
            trend, out[f"intercept_{metric}"], out[f"slope_{metric}"],
            out[f"intercept_std_{metric}"], out[f"slope_std_{metric}"],
            out[level_col], out[se_col], x_mean_column(out, metric),
            year_start=year_start, invalid_below=floor, fallback_floor=floor,
            level_mode="sen_line",
        )
        fitted = _as_float(out[f"intercept_{metric}"]) + _as_float(out[f"slope_{metric}"]) * dt
        keep = _kept(trend, fitted, floor, level_mode, agent)
        if (keep & (npos < min_years)).any():
            raise ValueError(f"{metric}: fitted line used with fewer than {min_years} years")
        sig = _significant(trend)
        has_line = np.isfinite(fitted)
        floored = has_line & ~keep & (fitted < floor - LEVEL_TOL) & (modes != "period_mean")
        floored &= (modes != "significant_line") | sig
        out[f"slope_type_{metric}"] = np.select(
            [npos == 0, npos < min_years, keep & sig, keep, floored, modes == "period_mean"],
            ["none", "null", "significant", "nonsignificant", "floored", "period"],
            default="zero",
        )
        out[f"{metric}_2020"] = level * unit
        out[f"{metric}_2020_error"] = level_se * unit
        out[f"{metric}_2020_line"] = line * unit
        out[f"{metric}_2020_line_error"] = line_se * unit
        period = np.maximum(np.nan_to_num(_as_float(out[level_col]), nan=floor), floor)
        out[f"{metric}_period"] = period * unit
        out[f"{metric}_period_error"] = np.maximum(_as_float(out[se_col]), 0.0) * unit
    out["level_mode"] = modes
    return out
