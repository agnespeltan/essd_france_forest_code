"""2020-level SE from lib/levels.py against a simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from tests import _runner  # noqa: F401  (pytest from repo root)
except ImportError:  # python3 tests/test_levels.py
    import _runner  # noqa: F401

from lib.levels import _fitted_or_fallback as _fof
from lib.levels import level_basis


def _fitted_or_fallback(trend, *cols, **kw):
    return _fof(trend, *(pd.Series(c, dtype=float) for c in cols), **kw)


def _ols(x, y):
    n = len(x)
    b, a = np.polyfit(x, y, 1)
    r = y - (a + b * x)
    mse = float(np.sum(r**2) / (n - 2))
    xm = float(np.mean(x))
    ssx = float(np.sum((x - xm) ** 2))
    return a, b, np.sqrt(mse * (1 / n + xm**2 / ssx)), np.sqrt(mse / ssx), xm


def test_level_se_matches_simulation():
    rng = np.random.default_rng(1)
    year_start = 1999
    x = np.arange(26, dtype=float)
    fits, ses = [], []
    for _ in range(2000):
        y = 0.01 + 0.0003 * x + rng.normal(0, 0.002, x.size)
        a, b, sa, sb, xm = _ols(x, y)
        level, level_se, *_ = _fitted_or_fallback(
            pd.Series(["increasing"]), [a], [b], [sa], [sb], [np.nan], [np.nan], [xm],
            year_start=year_start, invalid_below=0.0, fallback_floor=0.0,
            level_mode="sen_line",
        )
        fits.append(level[0])
        ses.append(level_se[0])
    emp = float(np.std(fits))
    assert abs(np.mean(ses) / emp - 1) < 0.05, (np.mean(ses), emp)


def test_fallback_rows_keep_fallback_se():
    level, level_se, slope, _, cov = _fitted_or_fallback(
        pd.Series(["no trend"]), [0.01], [0.001], [0.002], [0.0001], [0.02], [0.003], [np.nan],
        year_start=1999, invalid_below=0.0, fallback_floor=0.0, level_mode="significant_line",
    )
    assert level[0] == 0.02 and level_se[0] == 0.003 and slope[0] == 0 and cov[0] == 0


def test_sen_line_mode_uses_line_without_significance():
    level, _, slope, _, _ = _fitted_or_fallback(
        pd.Series(["no trend"]), [0.01], [0.001], [0.002], [0.0001], [0.02], [0.003], [12.5],
        year_start=1999, invalid_below=0.0, fallback_floor=0.0, level_mode="sen_line",
    )
    assert np.isclose(level[0], 0.01 + 0.001 * 21) and slope[0] == 0.001


def test_slope_types_and_period_columns():
    from lib.levels import add_2020_levels

    nan = np.nan
    # rows: significant / nonsignificant / floored (negative 2020) / null / none
    df = pd.DataFrame({
        "n_years_positive": [20, 20, 20, 5, 0],
        "trend_disturbance_rate": ["increasing", "no trend", "decreasing", "no trend", "no trend"],
        "intercept_disturbance_rate": [0.01, 0.01, 0.01, nan, nan],
        "slope_disturbance_rate": [0.001, 0.0001, -0.001, nan, nan],
        "intercept_std_disturbance_rate": [0.001] * 3 + [nan, nan],
        "slope_std_disturbance_rate": [0.0001] * 3 + [nan, nan],
        "x_mean_disturbance_rate": [12.5] * 3 + [nan, nan],
        "mean_disturbance_rate": [0.02, 0.02, 0.005, 0.003, 0.0],
        "mean_std_disturbance_rate": [0.001] * 4 + [0.0],
        "trend_mean_patch_size": ["no trend"] * 5,
        "intercept_mean_patch_size": [nan] * 5,
        "slope_mean_patch_size": [nan] * 5,
        "intercept_std_mean_patch_size": [nan] * 5,
        "slope_std_mean_patch_size": [nan] * 5,
        "x_mean_mean_patch_size": [nan] * 5,
        "median_mean_patch_size": [5.0] * 4 + [0.0],
        "median_std_mean_patch_size": [1.0] * 4 + [0.0],
    })
    out = add_2020_levels(df, year_start=1999, min_years=10, level_mode="sen_line")
    assert list(out["slope_type_disturbance_rate"]) == [
        "significant", "nonsignificant", "floored", "null", "none"]
    assert np.isclose(out.loc[1, "disturbance_rate_2020"], 0.01 + 0.0001 * 21)
    assert np.isclose(out.loc[2, "disturbance_rate_2020"], 0.005)  # floored → period mean
    assert np.allclose(out["disturbance_rate_period"], df["mean_disturbance_rate"])
    old = add_2020_levels(df, year_start=1999, min_years=10, level_mode="significant_line")
    assert list(old["slope_type_disturbance_rate"]) == [
        "significant", "zero", "floored", "null", "none"]
    # period_mean: every row takes the period mean; the line stays as a sensitivity column
    per = add_2020_levels(df, year_start=1999, min_years=10, level_mode="period_mean")
    assert np.allclose(per["disturbance_rate_2020"], df["mean_disturbance_rate"])
    assert list(per["slope_type_disturbance_rate"]) == [
        "period", "period", "period", "null", "none"]
    assert np.isclose(per.loc[1, "disturbance_rate_2020_line"], 0.01 + 0.0001 * 21)

    # per-agent: harvest = Sen line, natural (alias "unplanned") = period mean
    mixed = df.assign(agent=["harvest", "unplanned", "natural", "harvest", "natural"])
    pa = add_2020_levels(mixed, year_start=1999, min_years=10,
                         level_mode={"harvest": "sen_line", "natural": "period_mean"})
    assert np.isclose(pa.loc[0, "disturbance_rate_2020"], 0.01 + 0.001 * 21)  # harvest line
    assert np.isclose(pa.loc[1, "disturbance_rate_2020"], 0.02)               # natural mean
    assert list(pa["level_mode"]) == ["sen_line", "period_mean", "period_mean",
                                      "sen_line", "period_mean"]


def test_period_mean_keeps_significant_slope_for_labels():
    level, _, slope, _, cov = _fitted_or_fallback(
        pd.Series(["increasing", "no trend"]), [0.01, 0.01], [0.001, 0.001],
        [0.001, 0.001], [0.0001, 0.0001], [0.02, 0.02], [0.001, 0.001], [12.5, 12.5],
        year_start=1999, invalid_below=0.0, fallback_floor=0.0, level_mode="period_mean",
    )
    assert np.allclose(level, 0.02) and list(slope) == [0.001, 0.0] and np.allclose(cov, 0.0)


def test_per_agent_mode_needs_agent():
    try:
        _fitted_or_fallback(
            pd.Series(["no trend"]), [0.01], [0.001], [0.001], [0.0001], [0.02], [0.001],
            [12.5], year_start=1999, invalid_below=0.0, fallback_floor=0.0,
            level_mode={"harvest": "sen_line", "natural": "period_mean"},
        )
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_missing_x_mean_on_kept_row_raises():
    try:
        _fitted_or_fallback(
            pd.Series(["increasing"]), [0.01], [0.001], [0.002], [0.0001], [0.02], [0.003],
            [np.nan], year_start=1999, invalid_below=0.0, fallback_floor=0.0,
            level_mode="sen_line",
        )
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_level_basis_labels():
    mode = {"harvest": "sen_line", "natural": "period_mean"}
    assert level_basis(mode, "harvest", "disturbance_rate", 1999, 2024) == "2020, Sen line"
    assert level_basis(mode, "natural", "disturbance_rate", 1999, 2024) == "1999–2024 mean"
    assert level_basis(mode, "natural", "mean_patch_size", 1999, 2024) == "1999–2024 median"
    assert level_basis("significant_line", "harvest", "disturbance_rate", 1999, 2024) == "2020, significant line"


if __name__ == "__main__":
    _runner.run(globals())
