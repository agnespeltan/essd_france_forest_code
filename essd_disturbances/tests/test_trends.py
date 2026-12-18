"""Trend tests: BH q-values, Hamed–Rao, census denominator, majority patches."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from tests import _runner  # noqa: F401
except ImportError:
    import _runner  # noqa: F401

from lib.raster.patches import group_patch_stats, majority_patch_stats
from lib.trends.mann_kendall import MK_TESTS, bh_qvalues
from lib.trends.pipeline import _aggregate_annual, apply_trend_fdr


def test_bh_qvalues_known_vector():
    p = np.array([0.01, 0.04, 0.03, 0.005, np.nan])
    q = bh_qvalues(p)
    # sorted p: .005 .01 .03 .04 (m=4) → .02 .02 .04 .04
    assert np.allclose(q[:4], [0.02, 0.04, 0.04, 0.02]) and np.isnan(q[4])


def test_hamed_rao_rejects_less_on_ar1_without_trend():
    rng = np.random.default_rng(3)
    rej = {"original": 0, "hamed_rao": 0}
    for _ in range(300):
        e = np.zeros(26)
        for t in range(1, 26):
            e[t] = 0.7 * e[t - 1] + rng.normal()
        for k, fn in MK_TESTS.items():
            rej[k] += fn(e).trend != "no trend"
    assert rej["hamed_rao"] < rej["original"], rej


def test_fdr_drops_weak_trends():
    df = pd.DataFrame({
        "agent": ["harvest"] * 4, "gap_filled": 0, "n_years_positive": 20,
        "pvalue_disturbance_rate": [0.001, 0.04, 0.045, 0.5],
        "trend_disturbance_rate": ["increasing", "increasing", "decreasing", "no trend"],
    })
    out = apply_trend_fdr(df, alpha=0.05, min_years=10)
    assert list(out["trend_disturbance_rate"]) == ["increasing", "no trend", "no trend", "no trend"]


def test_greco_denominator_uses_census():
    # Two SERs in GRECO A; only SER 101 disturbed in 2000.
    df = pd.DataFrame({
        "TFV": ["1"], "FT": ["D"], "ser": [101], "GRECO": ["A"], "BG": ["Oceanic"],
        "year": [2000], "agent": ["harvest"], "area": [0.01], "total_area": [1.0],
        "patch_count": [3], "mean_patch_size": [2.0], "std_patch_size": [0.5],
    })
    census = pd.DataFrame({
        "ser": [101, 102], "TFV": ["1", "1"], "FT": ["D", "D"], "GRECO": ["A", "A"],
        "BG": ["Oceanic", "Oceanic"], "total_area": [1.0, 3.0],
    })
    cols = ["TFV", "FT", "GRECO", "BG"]
    old = _aggregate_annual(df, cols, 2000, 2000)
    new = _aggregate_annual(df, cols, 2000, 2000, census_area=census)
    assert np.isclose(old["disturbance_rate"].iloc[0], 0.01)
    assert np.isclose(new["disturbance_rate"].iloc[0], 0.01 / 4.0)


def test_majority_merges_patch_across_tfv():
    tfv = np.array([[1, 1, 2, 2]] * 2)
    agent = np.full_like(tfv, 3)
    mask = np.ones_like(tfv, dtype=bool)
    split = group_patch_stats(tfv, agent, mask)
    major = majority_patch_stats(tfv, agent, mask)
    assert split["patch_count"].sum() == 2
    assert major["patch_count"].sum() == 1
    assert major["pixel_count"].sum() == 8  # rates unchanged
    # Tie (4 vs 4) goes to the lower TFV code
    assert major.loc[major["patch_count"] == 1, "TFV"].item() == 1


def test_national_summary_ratio_of_sums():
    import importlib.util

    spec = importlib.util.spec_from_file_location("sens05", "05_trend_sensitivity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    nan = np.nan
    tr = pd.DataFrame({
        "agent": ["harvest", "harvest"], "total_area": [1.0, 3.0],
        "trend_disturbance_rate": ["increasing", "no trend"],
        "intercept_disturbance_rate": [0.01, nan], "slope_disturbance_rate": [0.001, nan],
        "intercept_std_disturbance_rate": [0.001, nan], "slope_std_disturbance_rate": [1e-4, nan],
        "x_mean_disturbance_rate": [12.5, nan],
        "mean_disturbance_rate": [0.02, 0.01], "mean_std_disturbance_rate": [0.001, 0.001],
    })
    nat = mod.national_summary(tr, year_start=1999, level_mode="sen_line").iloc[0]
    lvl = (1.0 * (0.01 + 0.021) + 3.0 * 0.01) / 4.0
    assert np.isclose(nat["rate_2020_pct"], 100 * lvl)
    assert np.isclose(nat["rate_trend_pct_of_2020_per_yr"], 100 * 0.001 / (4.0 * lvl))
    assert nat["n_significant"] == 1 and np.isclose(nat["area_share_significant_pct"], 25.0)



def test_period_mean_relative_se_iid_and_ar1():
    from lib.trends.national import period_mean_relative_se

    rng = np.random.default_rng(0)
    y = 50 + 10 * rng.standard_normal(26)
    st = period_mean_relative_se(y)
    assert np.isclose(st["rel_se"], y.std(ddof=1) / np.sqrt(26) / y.mean()) or st["lag1"] > 0
    # positive autocorrelation inflates the SE (n_eff < n)
    z = np.repeat(rng.standard_normal(13), 2) * 10 + 50
    sz = period_mean_relative_se(z)
    assert sz["lag1"] > 0 and sz["n_eff"] < 26
    assert np.isnan(period_mean_relative_se(np.zeros(26))["rel_se"])


def test_normalize_agent_codes():
    from lib.constants import normalize_agent

    out = normalize_agent([1, "2", "3", "unplanned", "Harvest", "fire", "x"])
    assert list(out[:6]) == ["natural", "natural", "harvest", "natural", "harvest", "natural"]
    assert pd.isna(out.iloc[6])


def test_bbox_labelling_matches_full_window():
    from scipy import ndimage

    from lib.raster.patches import _CONNECTIVITY_8, _component_stats

    rng = np.random.default_rng(3)
    code = rng.integers(0, 6, size=(120, 90)).astype(np.int32)
    code[rng.random(code.shape) < 0.5] = 0
    pc, mu, sd = _component_stats(code, 6)
    for g in range(6):
        lab, n = ndimage.label(code == g + 1, structure=_CONNECTIVITY_8)
        sizes = np.bincount(lab.ravel())[1:].astype(float)
        assert pc[g] == n
        if n:
            assert np.isclose(mu[g], sizes.mean()) and np.isclose(sd[g], sizes.std())


def test_pixel_cache_manifest_rules():
    from lib.raster.agb_cache import _cache_matches

    inputs = {"tfv": {"path": "t.tif", "size": 1, "mtime_ns": 5}}
    old = {"inputs": inputs, "years": [2016, 2017, 2018], "max_polygons": None}
    assert _cache_matches(old, {"inputs": inputs, "years": [2017], "max_polygons": None})
    assert not _cache_matches(old, {"inputs": inputs, "years": [2015], "max_polygons": None})
    assert not _cache_matches(old, {"inputs": inputs, "years": [2017], "max_polygons": 3})
    newer = {"tfv": {"path": "t.tif", "size": 1, "mtime_ns": 6}}
    assert not _cache_matches(old, {"inputs": newer, "years": [2017], "max_polygons": None})


if __name__ == "__main__":
    _runner.run(globals())
