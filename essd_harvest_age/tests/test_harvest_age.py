"""Unit tests for the harvest-age SE helpers (run: python3 tests/test_harvest_age.py)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lib.harvest_age.attach import between_var as _between_var  # noqa: E402
from lib.harvest_age.shrink import _leave_out, estimate_cv, shrink_ser_to_greco  # noqa: E402
from lib.nfi.harvest_ages import weighted_mean  # noqa: E402
from lib.nfi.harvest_ages import clustered_se, plot_cut_share  # noqa: E402


def test_clustered_se_one_tree_per_plot_is_plain_se():
    x = np.array([10.0, 20.0, 30.0, 40.0])
    g = 4 / 3
    assert np.isclose(clustered_se(x, np.arange(4)), np.sqrt(g * np.sum((x - x.mean()) ** 2)) / 4)


def test_clustered_se_grows_with_within_plot_correlation():
    x = np.array([10.0, 10.0, 40.0, 40.0])
    paired = clustered_se(x, np.array([0, 0, 1, 1]))
    independent = clustered_se(x, np.arange(4))
    assert paired > independent


def test_between_var_is_moment_estimate_floored_at_zero():
    means = pd.Series([50.0, 60.0, 70.0])
    assert np.isclose(_between_var(means, pd.Series([0.0, 0.0, 0.0])), 100.0)
    assert _between_var(means, pd.Series([20.0, 20.0, 20.0])) == 0.0
    assert np.isnan(_between_var(pd.Series([50.0]), pd.Series([1.0])))


def test_leave_out_matches_direct_moments():
    rng = np.random.default_rng(0)
    a, b = rng.normal(60, 20, 40), rng.normal(80, 30, 15)
    allx = np.concatenate([a, b])
    n, m, s = _leave_out(allx.size, allx.mean(), allx.std(ddof=1), b.size, b.mean(), b.std(ddof=1))
    assert n == a.size and np.isclose(m, a.mean()) and np.isclose(s, a.std(ddof=1))


def test_weighted_mean_skips_missing_weights():
    assert np.isclose(weighted_mean(np.array([10.0, 30.0, 99.0]), np.array([1.0, 3.0, np.nan])), 25.0)


def test_shrinkage_weights_follow_precision():
    ser = pd.DataFrame({"TFV": [1, 1], "ser": [101, 102], "mean_harvest_age": [100.0, 100.0],
                        "mean_harvest_age_err": [0.1, 1000.0]})
    greco = pd.DataFrame({"TFV": [1], "GRECO": ["A"], "mean_harvest_age": [50.0], "mean_harvest_age_err": [2.0]})
    out = shrink_ser_to_greco(ser, greco, cv=0.2)
    assert np.isclose(out["mean_harvest_age"].iloc[0], 100.0, atol=0.01)  # precise SER kept
    assert np.isclose(out["mean_harvest_age"].iloc[1], 50.0, atol=0.01)  # noisy SER → GRECO
    # uninformative SER: SE → sqrt(τ² + s_G²), τ = 0.2 × 50
    assert np.isclose(out["mean_harvest_age_err"].iloc[1], np.sqrt(10.0**2 + 2.0**2), atol=0.05)


def test_estimate_cv_recovers_between_ser_spread():
    rng = np.random.default_rng(1)
    rows, sers = [], []
    for k, ser in enumerate(range(101, 141)):
        mu = 80.0 * (1 + 0.15 * rng.standard_normal())
        x = rng.normal(mu, 20.0, 400)
        sers.append(x)
        rows.append({"TFV": 1, "ser": ser, "count": x.size, "mean": x.mean(), "std": x.std(ddof=1),
                     "mean_harvest_age_err": x.std(ddof=1) / np.sqrt(x.size)})
    allx = np.concatenate(sers)
    greco = pd.DataFrame({"TFV": [1], "GRECO": ["A"], "count": [allx.size], "mean": [allx.mean()],
                          "std": [allx.std(ddof=1)]})
    cv = estimate_cv(pd.DataFrame(rows), greco, min_count=5)
    assert 0.10 < cv < 0.20, cv


def test_plot_cut_share():
    m = pd.DataFrame({"IDP": [1, 1, 1, 1, 2, 2], "coupe": [1.0, np.nan, np.nan, np.nan, 1.0, 1.0]})
    share = plot_cut_share(m)
    assert np.isclose(share[1], 0.25) and np.isclose(share[2], 1.0)


if __name__ == "__main__":
    tests = [(k, v) for k, v in dict(globals()).items() if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok    {name}")
    print(f"{len(tests)}/{len(tests)} passed")
