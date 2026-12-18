"""National aggregation (lib/figures/national.py): weights, TFV-block SE, series rate SE."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from tests import _runner  # noqa: F401
except ImportError:
    import _runner  # noqa: F401

from lib.trends.national import block_permutation_sen, thin_series_sensitivity
from lib.figures.common import AGBD_LOSS_COLUMN, AGBD_LOSS_ERROR_COLUMN, PATCH_COUNT_WEIGHT_COLUMN
from lib.figures.national import (
    _mean_tfv,
    _series_rate_se,
    _weight_col_for_value,
    se_lost_agb_national,
    var_sum_oneway_block,
)


def test_tfv_block_variance_shares_shock_within_tfv():
    sig = np.array([1.0, 2.0, 3.0])
    # TFV a: rows 0, 1 share one shock → (1 + 2)²; TFV b: 3²
    assert np.isclose(var_sum_oneway_block(sig, np.array(["a", "a", "b"])), 9.0 + 9.0)
    assert np.isclose(var_sum_oneway_block(sig, np.array(["a", "b", "c"])), 1 + 4 + 9)


def test_weights_per_quantity():
    assert _weight_col_for_value(AGBD_LOSS_COLUMN) == "d_area_2020"
    assert _weight_col_for_value("mean_patch_size_2020") == PATCH_COUNT_WEIGHT_COLUMN
    assert _weight_col_for_value("d_area_2020_perc") == "total_area"


def test_severity_mean_weighted_by_disturbed_area():
    df = pd.DataFrame({
        "TFV": [1, 2],
        AGBD_LOSS_COLUMN: [10.0, 40.0],
        AGBD_LOSS_ERROR_COLUMN: [1.0, 1.0],
        "d_area_2020": [3.0, 1.0],
        "total_area": [1.0, 100.0],  # must not be used for severity
    })
    mean, se = _mean_tfv(df, AGBD_LOSS_COLUMN, AGBD_LOSS_ERROR_COLUMN)
    assert np.isclose(mean, (3 * 10 + 1 * 40) / 4)
    assert np.isclose(se, np.sqrt(3**2 + 1**2) / 4)  # independent TFVs


def test_series_rate_se_only_for_period_mean_agents():
    df = pd.DataFrame({"TFV": [1, 2], "lost_agb_error_severity": [0.3, 0.4],
                       "lost_agb_error": [9.0, 9.0]})
    modes = {"harvest": "sen_line", "natural": "period_mean"}
    rel = {"natural": 0.1, "harvest": 0.05}
    rate, rate_se, flux_se = _series_rate_se(
        "natural", df, 0.25, 0.9, 2.0, 99.0, level_mode=modes, national_rate_rel_se=rel)
    assert rate == 0.25 and np.isclose(rate_se, 0.025)
    assert np.isclose(flux_se, np.sqrt((2.0 * 0.1) ** 2 + 0.3**2 + 0.4**2))
    # sen_line agent: unchanged
    assert _series_rate_se("harvest", df, 0.25, 0.9, 2.0, 99.0, level_mode=modes,
                           national_rate_rel_se=rel) == (0.25, 0.9, 99.0)
    # no series SE available: unchanged
    assert _series_rate_se("natural", df, 0.25, 0.9, 2.0, 99.0, level_mode=modes,
                           national_rate_rel_se=None) == (0.25, 0.9, 99.0)


def test_total_loss_se_uses_tfv_blocks():
    df = pd.DataFrame({"TFV": [1, 1, 2], "lost_agb_error": [1.0, 1.0, 2.0]})
    assert np.isclose(se_lost_agb_national(df), np.sqrt(2.0**2 + 2.0**2))


def test_block_permutation_sen_detects_trend_and_is_calibrated():
    x = np.arange(1999, 2025, dtype=float)
    noise = np.random.default_rng(1).normal(0, 1, x.size)
    trend = block_permutation_sen(x, 10 + 0.5 * (x - 1999) + noise, n_perm=499)
    assert trend["p_block_permutation"] < 0.01 and trend["block_years"] == 5
    # White noise: the false-positive rate at p < 0.05 stays near 5 %.
    p = [block_permutation_sen(x, np.random.default_rng(100 + k).normal(0, 1, x.size),
                               n_perm=99, seed=k)["p_block_permutation"] for k in range(200)]
    assert np.mean(np.array(p) < 0.05) < 0.10


def test_thin_series_sensitivity_recent_onset():
    years = list(range(1999, 2025))
    # Series A: disturbed every year (not thin). Series B: zeros, then 4 recent years.
    a = np.full(len(years), 2.0)
    b = np.zeros(len(years))
    b[-4:] = 1.0
    idx = pd.MultiIndex.from_tuples([("1", 101, "harvest"), ("2", 101, "harvest")],
                                    names=["TFV", "ser", "agent"])
    annual = pd.DataFrame([a, b], index=idx, columns=years)
    trends = pd.DataFrame({"TFV": [1, 2], "ser": [101, 101], "agent": ["harvest"] * 2,
                           "gap_filled": 0, "total_area": [100.0, 100.0],
                           "disturbance_rate_2020": [0.02, b.mean() / 100.0]})
    out = thin_series_sensitivity(trends, annual, min_years=10,
                                  windows={"recent": (2021, 2024)}, onset_year=2015)
    r = out.set_index("alternative")
    assert r["n_thin"].iloc[0] == 1 and r["n_thin_half_after_onset"].iloc[0] == 1
    nat = (0.02 + b.mean() / 100.0) / 2
    assert np.isclose(r.loc["recent", "rate_2020_alt_pct"], 100 * (0.02 + 0.01) / 2)
    assert np.isclose(r.loc["recent", "change_pct"], 100 * (0.015 / nat - 1))
    assert r.loc["recent_upper", "rate_2020_alt_pct"] >= r.loc["recent", "rate_2020_alt_pct"]
    # Mostly-zero series: Sen slope 0 and median 0, so its Sen line is 0 at 2020.
    assert np.isclose(r.loc["sen_line", "rate_2020_alt_pct"], 100 * 0.02 / 2)
    assert r["trend_ols_pct_per_yr"].iloc[0] > 0


if __name__ == "__main__":
    _runner.run(globals())
