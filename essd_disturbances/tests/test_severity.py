"""Block-bootstrap severity SEs (lib/raster/agb_stats.py, lib/severity/agb_loss.py)."""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    from tests import _runner  # noqa: F401
except ImportError:
    import _runner  # noqa: F401

from lib.raster.agb_stats import block_bootstrap_se
from lib.raster.agb_stats import stand_replacing
from lib.severity.agb_loss import (
    _MID_MEAN_VARIANCE_FACTOR,
    SEVERITY_STATS,
    assign_conservative_severity,
)


def test_iid_tiles_match_analytic_median_se():
    rng = np.random.default_rng(0)
    n_tiles, per_tile = 100, 50
    v = rng.normal(150.0, 40.0, n_tiles * per_tile)
    t = np.repeat(np.arange(n_tiles), per_tile)
    out = block_bootstrap_se(v, t, n_boot=400, rng=rng)
    analytic = np.sqrt(np.pi / 2) * 40.0 / np.sqrt(v.size)
    assert out["n_tiles"] == n_tiles
    assert abs(out["boot_se_q50"] / analytic - 1) < 0.15, (out["boot_se_q50"], analytic)


def test_correlated_tiles_inflate_se():
    rng = np.random.default_rng(0)
    n_tiles, per_tile = 100, 50
    tile_effect = np.repeat(rng.normal(0, 30.0, n_tiles), per_tile)
    v = 150.0 + tile_effect + rng.normal(0, 25.0, n_tiles * per_tile)
    t = np.repeat(np.arange(n_tiles), per_tile)
    out = block_bootstrap_se(v, t, n_boot=400, rng=rng)
    analytic = np.sqrt(np.pi / 2) * np.std(v) / np.sqrt(v.size)
    assert out["boot_se_q50"] > 3 * analytic


def test_severity_uses_bootstrap_and_design_effect():
    base = {
        "q50_before": 200.0, "q05_after": 10.0, "q50_after": 50.0,
        "std_before": 60.0, "std_after": 40.0, "n_before": 10_000, "n_after": 10_000,
        "agent": "harvest",
    }
    rows = pd.DataFrame([
        {**base, "boot_se_q50_before": 6.0, "boot_se_mid_after": 4.0,
         "n_tiles_before": 50, "n_tiles_after": 50},
        {**base, "boot_se_q50_before": np.nan, "boot_se_mid_after": np.nan,
         "n_tiles_before": 2, "n_tiles_after": 2},
    ])
    out = assign_conservative_severity(rows, "median_q05")
    assert np.isclose(out.loc[0, "agb_lost"], 170.0)
    assert np.isclose(out.loc[0, "agb_lost_error"], np.sqrt(36.0 + 16.0))
    # Row 1 has too few tiles: analytic SE × the design effect of row 0, so it matches row 0.
    assert np.isclose(out.loc[1, "agb_lost_error"], out.loc[0, "agb_lost_error"], rtol=1e-6)


def test_mid_mean_variance_factor_by_simulation():
    rng = np.random.default_rng(1)
    n, reps = 200, 5000
    x = rng.normal(0.0, 1.0, (reps, n))
    mid = 0.5 * (np.quantile(x, 0.05, axis=1) + x.mean(axis=1))
    ratio = mid.var(ddof=1) / (1.0 / n)
    assert abs(ratio / _MID_MEAN_VARIANCE_FACTOR - 1) < 0.05, (ratio, _MID_MEAN_VARIANCE_FACTOR)


def test_iid_tiles_mean_se():
    rng = np.random.default_rng(2)
    n_tiles, per_tile = 100, 50
    v = rng.normal(150.0, 40.0, n_tiles * per_tile)
    t = np.repeat(np.arange(n_tiles), per_tile)
    out = block_bootstrap_se(v, t, n_boot=400, rng=rng)
    assert abs(out["boot_se_mean"] / (40.0 / np.sqrt(v.size)) - 1) < 0.15
    assert np.isfinite(out["boot_se_mid_mean"])


def test_three_statistics_and_default():
    row = pd.DataFrame([{
        "q50_before": 200.0, "mean_before": 190.0, "q05_after": 10.0, "q50_after": 50.0,
        "mean_after": 70.0, "std_before": 60.0, "std_after": 40.0,
        "n_before": 10_000, "n_after": 10_000, "agent": "harvest",
    }])
    out = assign_conservative_severity(row)
    assert np.isclose(out.loc[0, "agb_lost_median_q05"], 200.0 - 30.0)
    assert np.isclose(out.loc[0, "agb_lost_mean_q05"], 190.0 - 40.0)
    assert np.isclose(out.loc[0, "agb_lost_mean"], 190.0 - 70.0)
    assert np.isclose(out.loc[0, "agb_lost"], out.loc[0, "agb_lost_mean_q05"])
    assert np.isclose(out.loc[0, "relative_agb_lost_mean"], 100.0 * 120.0 / 190.0)
    assert out.loc[0, "severity_stat"] == "mean_q05"
    other = assign_conservative_severity(row, "mean")
    assert np.isclose(other.loc[0, "agb_lost"], 120.0)
    for st in SEVERITY_STATS:
        assert np.isclose(other.loc[0, f"agb_lost_{st}"], out.loc[0, f"agb_lost_{st}"])


def test_aggregate_level_carries_mean_bootstrap():
    from lib.severity.pipeline import _aggregate_level

    df = pd.DataFrame({
        "year_range": ["2016-2019"] * 2, "TFV": ["1", "1"], "agent": ["harvest"] * 2,
        "mean": [100.0, 120.0], "std": [30.0, 30.0], "count": [10, 10],
        "boot_se_mean": [3.0, 4.0], "boot_se_mid_mean": [5.0, 5.0], "n_tiles": [6, 6],
    })
    out = _aggregate_level(df, "2016-2019", ["TFV", "agent"]).iloc[0]
    assert np.isclose(out["mean"], 110.0)
    assert np.isclose(out["boot_se_mean"], 5.0 / 2)
    assert np.isclose(out["boot_se_mid_mean"], np.sqrt(50.0) / 2)


def test_stand_replacing_threshold():
    # ΔNBR × 1000, positive = loss; -32768 = no ΔNBR
    dnbr = np.array([300, 270, 269, -50, -32768], dtype=np.int16)
    assert list(stand_replacing(dnbr, 0.27)) == [True, True, False, False, False]


def test_latest_dnbr_takes_band_of_latest_year():
    import tempfile
    from pathlib import Path

    import rasterio
    from rasterio.transform import from_origin

    from lib.raster.agent_stack import DNBR_NODATA, materialize_latest_dnbr

    d = Path(tempfile.mkdtemp())
    prof = dict(driver="GTiff", height=32, width=32, crs="EPSG:2154",
                transform=from_origin(0, 960, 30, 30), tiled=True, blockxsize=16, blockysize=16)
    year = np.zeros((32, 32), dtype=np.uint16)
    year[0, 0], year[0, 1], year[0, 2] = 1985, 1987, 1986
    with rasterio.open(d / "year.tif", "w", count=1, dtype="uint16", nodata=0, **prof) as dst:
        dst.write(year, 1)
    stack = np.full((3, 32, 32), -32768, dtype=np.int16)
    stack[0, 0, 0] = 400          # 1985 event, ΔNBR 0.400
    stack[2, 0, 1] = 120          # 1987 event, ΔNBR 0.120
    stack[0, 0, 1] = 900          # older 1985 value on the same pixel: must be ignored
    # (0, 2): latest year 1986 but no ΔNBR in band 2 → nodata
    with rasterio.open(d / "stack.tif", "w", count=3, dtype="int16", nodata=-32768, **prof) as dst:
        dst.write(stack)
    out = materialize_latest_dnbr(d / "stack.tif", d / "year.tif", d / "dnbr.tif",
                                  first_year=1985, stack_scale=1000, block_size=16)
    with rasterio.open(out) as src:
        v = src.read(1)
    assert v[0, 0] == 400 and v[0, 1] == 120 and v[0, 2] == DNBR_NODATA
    assert (v[1:] == DNBR_NODATA).all()


def test_grid_mismatch_raises(tmp=None):
    import tempfile
    from pathlib import Path

    import rasterio
    from rasterio.transform import from_origin

    from lib.raster.agb_stats import check_same_grid

    d = Path(tempfile.mkdtemp())
    for name, shape in (("a.tif", (4, 4)), ("b.tif", (4, 5))):
        with rasterio.open(d / name, "w", driver="GTiff", height=shape[0], width=shape[1],
                           count=1, dtype="int16", crs="EPSG:2154",
                           transform=from_origin(0, 120, 30, 30)) as dst:
            dst.write(np.zeros(shape, dtype="int16"), 1)
    check_same_grid(str(d / "a.tif"), str(d / "a.tif"))
    try:
        check_same_grid(str(d / "a.tif"), str(d / "b.tif"))
    except ValueError:
        return
    raise AssertionError("grid mismatch not detected")


if __name__ == "__main__":
    _runner.run(globals())
