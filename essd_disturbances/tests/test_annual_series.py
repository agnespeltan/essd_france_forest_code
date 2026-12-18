"""Smoke test for the SI14 raw-vs-fitted annual series figure."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd

try:
    from tests import _runner  # noqa: F401
except ImportError:
    import _runner  # noqa: F401

from lib.figures.fig_annual_series import _row, plot_example_series

STRATA = (("harvest", "1", 640, "test"), ("natural", "51", 621, "test"))
YEARS = np.arange(1999, 2025)


def _series():
    rows = []
    for agent, tfv, ser, _ in STRATA:
        for y in YEARS:
            rows.append(dict(agent=agent, TFV=tfv, ser=ser, GRECO="F", year=y,
                             disturbance_rate=0.002 + 0.0001 * (y - 1999),
                             mean_patch_size=5.0))
    return pd.DataFrame(rows)


def _trends():
    base = dict(GRECO="F", total_area=0.25, level_mode="sen_line",
                intercept_disturbance_rate=0.002, slope_disturbance_rate=0.0001,
                trend_disturbance_rate="increasing", qvalue_disturbance_rate=0.01,
                disturbance_rate_period=0.0033, disturbance_rate_period_error=0.0002,
                disturbance_rate_2020=0.0041, disturbance_rate_2020_error=0.0003,
                intercept_mean_patch_size=5.0, slope_mean_patch_size=0.0,
                trend_mean_patch_size="no trend", qvalue_mean_patch_size=np.nan,
                mean_patch_size_period=0.45, mean_patch_size_period_error=0.02,
                mean_patch_size_2020=0.45, mean_patch_size_2020_error=0.02)
    return pd.DataFrame([{**base, "agent": a, "TFV": t, "ser": s} for a, t, s, _ in STRATA])


def test_plot_writes_png():
    with tempfile.TemporaryDirectory() as d:
        out = plot_example_series(_series(), _trends(), Path(d) / "si14.png",
                                  year_start=1999, year_end=2024, strata=STRATA)
        assert out.is_file() and out.stat().st_size > 0


def test_row_requires_unique_match():
    tr = _trends()
    for bad, tfv in ((pd.concat([tr, tr]), "1"), (tr, "999")):
        try:
            _row(bad, "harvest", tfv, 640)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


if __name__ == "__main__":
    _runner.run(globals())
