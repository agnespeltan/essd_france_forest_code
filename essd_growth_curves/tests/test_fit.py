"""Tests for the growth-curve fit (run: python -m pytest tests -q from essd_growth_curves)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lib.fit.age_shifts import _side_rise, delta_g_draws, delta_g_species_table  # noqa: E402
from lib.fit.bootstrap import _draw_row, bootstrap_pair, fit_draw, summarise, summarise_dg  # noqa: E402
from lib.fit.chapman_richards import chapman_richards  # noqa: E402
from lib.fit.curves import agb, metrics, row_params  # noqa: E402
from lib.fit.preprocess import apply_age_shifts  # noqa: E402
from lib.fit.simple import _vp_results, fit_simple_tfv, fit_vp  # noqa: E402
from lib.raster_stats.common import iter_row_strips, summarize_pixels  # noqa: E402
from lib.raster_stats.efda import prior_event_mask, stand_replacing_mask  # noqa: E402
from lib.sensitivity.metrics import nfi_metrics, series_metrics  # noqa: E402

TAUS = (0.25, 0.5, 0.75)
CFG = {"simple": {"c_min": 1.0, "curve_form": "cr", "fallback": True}, "tail_trim_age": None}


def _frame(fun, greco="A", ages=None, noise=0.0, seed=0):
    """One TFV × GRECO in the fit-input format (EFDA ≤ 35 yr, GAMI above)."""
    ages = np.arange(2, 111, 1.0) if ages is None else ages
    rng = np.random.default_rng(seed)
    d = {"TFV": "1", "grid": greco, "age": ages, "age_raw": ages, "age_shifted": True,
         "source": np.where(ages <= 35, "efda", "gami"), "biomasseM_count": 100}
    for tau, f in zip(TAUS, (0.8, 1.0, 1.2)):
        d[f"biomasseM_{int(100 * tau)}th"] = f * fun(ages) * (1 + noise * rng.standard_normal(len(ages)))
    return pd.DataFrame(d)


def _series(fun, ages):
    return [{"tau": t, "x": ages, "y": f * fun(ages), "ymax": float(np.max(f * fun(ages)))}
            for t, f in zip(TAUS, (0.8, 1.0, 1.2))]


def test_stand_replacing_mask(tmp_path):
    prof = {"driver": "GTiff", "height": 1, "width": 4, "count": 1, "dtype": "int16",
            "crs": "EPSG:2154", "transform": from_origin(0, 30, 30, 30), "nodata": -32768}
    paths = {}
    for name, vals in {"latest_year": [2000, 2000, 2010, 2000], "nbr": [-5000, -2000, -5000, -32768]}.items():
        paths[name] = str(tmp_path / f"{name}.tif")
        with rasterio.open(paths[name], "w", **prof) as dst:
            dst.write(np.array([vals], dtype=np.int16), 1)
    year = np.array([[2000, 2000, 2000, 2000]])
    m = stand_replacing_mask(paths, Window(0, 0, 4, 1), year, 0.27)
    # severe & same event | too mild | other (later) event | severity missing
    assert m.tolist() == [[True, False, False, False]]


def test_prior_events(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("p00c", Path(__file__).resolve().parents[1] / "00c_build_prior_events.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    years = np.array([2000, 2005, 2010])
    # pixels: latest 2010 after SR 2000 | latest 2010 after mild 2005 | latest 2005 (2010 not before) | no year
    year = np.array([[2010, 2010, 2005, 0]])
    agent = np.full((3, 1, 4), 255, np.uint8)
    sev = np.full((3, 1, 4), -32768, np.int16)
    agent[0, 0, 0], sev[0, 0, 0] = 1, 500
    agent[1, 0, 1], sev[1, 0, 1] = 3, 100
    agent[2, 0, 2], sev[2, 0, 2] = 1, 900
    n, mx = m.prior_events(year, agent, sev, years, 255, 1, -32768)
    assert n.tolist() == [[1, 1, 0, -32768]] and mx.tolist() == [[500, 100, -32768, -32768]]
    prof = {"driver": "GTiff", "height": 1, "width": 4, "count": 2, "dtype": "int16",
            "crs": "EPSG:2154", "transform": from_origin(0, 30, 30, 30), "nodata": -32768}
    path = str(tmp_path / "prior.tif")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(np.stack([n, mx]))
    w = Window(0, 0, 4, 1)
    assert prior_event_mask(path, w, "sr", 0.27, 1000).tolist() == [[True, False, False, False]]
    assert prior_event_mask(path, w, "any", 0.27, 1000).tolist() == [[True, True, False, False]]


def test_summarize_pixels():
    rng = np.random.default_rng(0)
    tfv = rng.choice(np.array([10, 20, 99], dtype=np.int16), 3000)
    age = rng.choice(np.array([2001, 2005], dtype=np.uint16), 3000)
    agb = rng.gamma(2.0, 40.0, 3000).astype(np.float32)
    agb[:50] = np.nan
    s = summarize_pixels({"biomasseM": agb}, age, tfv, grid="B", excluded_tfv=["99"])
    assert s["TFV"].tolist() == ["10", "10", "20", "20"] and s["year"].tolist() == [2001, 2005] * 2
    assert s["grid"].eq("B").all()
    for _, row in s.iterrows():
        v = agb[(tfv == int(row["TFV"])) & (age == row["year"])].astype(np.float64)
        v = v[~np.isnan(v)]
        assert row["biomasseM_count"] == v.size
        assert np.isclose(row["biomasseM_min"], v.min()) and np.isclose(row["biomasseM_max"], v.max())
        assert np.isclose(row["biomasseM_sum"], v.sum(), rtol=1e-6)
        for q in (5, 50, 95):
            assert np.isclose(row[f"biomasseM_{q}th"], np.percentile(v, q), rtol=1e-6)


def test_iter_row_strips_cover_window():
    w = Window(10.0000001, 5, 7, 11)
    strips = list(iter_row_strips(w, rows=4))
    assert [s.height for s, _ in strips] == [4, 4, 3]
    assert all(s.col_off == 10 and s.width == 7 for s, _ in strips)
    assert [r for _, r in strips] == [slice(0, 4), slice(4, 8), slice(8, 11)]
    assert strips[-1][0].row_off == 13


def test_efda_event_severity(tmp_path):
    """00b: severity of the band of each pixel's EFDA year, sign flipped (loss < 0)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("b00b", Path(__file__).resolve().parents[1] / "00b_build_efda_severity.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    prof = {"driver": "GTiff", "height": 1, "width": 4, "crs": "EPSG:2154",
            "transform": from_origin(0, 30, 30, 30)}
    year = tmp_path / "year.tif"
    with rasterio.open(year, "w", count=1, dtype="uint16", nodata=0, **prof) as dst:
        dst.write(np.array([[1985, 1987, 0, 1986]], dtype=np.uint16), 1)
    sev = tmp_path / "sev.tif"
    bands = np.array([[[300, 1, 2, 3]], [[4, 5, 6, -32768]], [[7, 450, 9, 10]]], dtype=np.int16)
    with rasterio.open(sev, "w", count=3, dtype="int16", nodata=-32768, **prof) as dst:
        dst.write(bands)
    cfg = {"features_root": str(tmp_path), "output_dir": str(tmp_path), "agent_first_year": 1985,
           "latest_year_raster": str(year),
           "rasters": {"severity_stack": str(sev), "nbr_change": str(tmp_path / "out.tif")}}
    out = mod.build(cfg, force=True)
    with rasterio.open(out) as src:
        assert src.read(1).tolist() == [[-300, -450, -32768, -32768]]


def test_side_rise():
    assert _side_rise(np.array([3.0, 1.0, 2.0]), 1) == (2.0, 1.0)
    assert _side_rise(np.array([1.0, 2.0, 3.0]), 0)[0] == 0.0  # minimum at an edge: no left rise


def test_delta_g_species_and_group():
    rows = []
    for g, dg in zip("ABC", (-10.0, -12.0, -20.0)):  # oak: 3 reliable strata → species value
        rows.append(("1", g, 500, dg, 0.5, 0.5))
    rows.append(("1", "D", 100, -40.0, 0.5, 0.5))   # too few pixels
    rows.append(("1", "E", 500, -38.0, 0.5, 0.02))  # flat on one side → not a real minimum
    rows.append(("9", "A", 500, -2.0, 0.5, 0.5))    # beech: 1 reliable stratum → broadleaf group
    rows.append(("52", "A", 500, -18.0, 0.5, 0.5))  # Scots pine: conifer reference
    strata = pd.DataFrame(rows, columns=["TFV", "greco", "n_efda", "delta_G", "rise_left", "rise_right"])
    cfg = {"simple": {"delta_g_min_pixels": 300, "delta_g_min_rise": 0.1,
                                            "delta_g_min_strata": 3}}
    table, diag = delta_g_species_table(cfg, strata, tfvs=["1", "9", "52", "64"])
    t = table.set_index("TFV")
    assert t.loc["1", "delta_G_source"] == "species" and t.loc["1", "delta_G"] == -12.0
    assert t.loc["9", "delta_G_source"] == "group"
    assert t.loc["9", "delta_G"] == np.median([-10.0, -12.0, -20.0, -2.0])  # all reliable broadleaf strata
    assert t.loc["64", "delta_G_source"] == "group" and t.loc["64", "delta_G"] == -18.0  # conifer group
    assert int(diag["reliable"].sum()) == 5


def test_delta_g_group_tfv():
    """A TFV in delta_g_group_tfv takes the group value; its strata stay out of the group median."""
    rows = [("100", g, 500, dg, 0.5, 0.5) for g, dg in zip("ABC", (-10.0, -12.0, -20.0))]
    rows += [("111", g, 500, dg, 0.5, 0.5) for g, dg in zip("ABC", (10.0, 15.0, 7.0))]
    strata = pd.DataFrame(rows, columns=["TFV", "greco", "n_efda", "delta_G", "rise_left", "rise_right"])
    cfg = {"simple": {"delta_g_min_pixels": 300, "delta_g_min_rise": 0.1, "delta_g_min_strata": 3,
                      "delta_g_group_tfv": [111]}}
    t = delta_g_species_table(cfg, strata)[0].set_index("TFV")
    assert t.loc["100", "delta_G_source"] == "species" and t.loc["100", "delta_G"] == -12.0
    assert t.loc["111", "delta_G_source"] == "group (set)" and t.loc["111", "delta_G"] == -12.0
    assert t.loc["111", "n_reliable"] == 3
    for tfv in ("100", "111"):  # bootstrap of the median over the same strata
        r = t.loc[tfv]
        assert r["delta_G_se_boot"] > 0
        assert -20.0 <= r["delta_G_ci95_lo"] <= r["delta_G"] <= r["delta_G_ci95_hi"] <= -10.0
    t2 = delta_g_species_table(cfg, strata.iloc[::-1])[0].set_index("TFV")
    assert np.allclose(t2.loc[["100", "111"], "delta_G_se_boot"], t.loc[["100", "111"], "delta_G_se_boot"])


def test_delta_g_edge_rule():
    """A TFV median within delta_g_edge_margin of the search edge falls back to its group."""
    rows = [("14", g, 500, dg, 0.5, 0.5) for g, dg in zip("ABC", (-38.0, -36.0, -20.0))]  # median −36
    rows += [("1", g, 500, dg, 0.5, 0.5) for g, dg in zip("ABC", (-10.0, -12.0, -14.0))]
    strata = pd.DataFrame(rows, columns=["TFV", "greco", "n_efda", "delta_G", "rise_left", "rise_right"])
    cfg = {"simple": {"delta_g_min_pixels": 300, "delta_g_min_rise": 0.1,
                                            "delta_g_min_strata": 3, "delta_g_range": [-40, 25],
                                            "delta_g_edge_margin": 5}}
    t = delta_g_species_table(cfg, strata)[0].set_index("TFV")
    assert t.loc["14", "delta_G_source"] == "group (edge)"
    assert t.loc["14", "delta_G"] == np.median([-38.0, -36.0, -20.0, -10.0, -12.0, -14.0])
    assert t.loc["1", "delta_G_source"] == "species" and t.loc["1", "delta_G"] == -12.0
    at_limit = strata.copy()
    at_limit.loc[at_limit["TFV"] == "14", "delta_G"] = [-38.0, -35.0, -20.0]  # median −35
    t = delta_g_species_table(cfg, at_limit)[0].set_index("TFV")
    assert t.loc["14", "delta_G_source"] == "group (edge)"  # median −35 = edge + margin: strict → group
    cfg["simple"]["delta_g_edge_margin"] = 0
    assert delta_g_species_table(cfg, strata)[0].set_index("TFV").loc["14", "delta_G_source"] == "species"


def test_apply_age_shifts_column():
    df = pd.DataFrame({"TFV": ["1", "1"], "grid": ["A", "A"], "age": [10.0, 50.0], "source": ["efda", "gami"]})
    sh = pd.DataFrame({"TFV": ["1"], "delta_G": [-15.0], "delta_G_q25": [-20.0], "delta_E": [0.0]})
    assert apply_age_shifts(df, sh)["age"].tolist() == [10.0, 35.0]
    assert apply_age_shifts(df, sh, "delta_G_q25")["age"].tolist() == [10.0, 30.0]
    assert apply_age_shifts(df, sh, "none")["age"].tolist() == [10.0, 50.0]


def test_linear_refit_recovers_a():
    ages = np.arange(2, 111, 1.0)
    ser = _series(lambda t: chapman_richards(t, 200.0, 0.03, 2.0), ages)
    res = _vp_results(ser, 0.03, 2.0, linear=False)
    np.testing.assert_allclose([res[t]["params"][0] for t in TAUS], [160.0, 200.0, 240.0], rtol=1e-6)


def test_c_min_respected():
    f = _frame(lambda t: chapman_richards(t, 200.0, 0.05, 0.7), noise=0.01)
    out = fit_simple_tfv(f, "biomasseM", "1", ["A"], CFG)
    assert (out[["c_25", "c_50", "c_75"]] >= 1.0 - 1e-9).all(axis=None)


def test_b_floor_takes_species_shape():
    a = _frame(lambda t: chapman_richards(t, 200.0, 0.04, 2.0), "A", noise=0.01)
    b = _frame(lambda t: 2.0 * t, "B", noise=0.01)  # no saturation → b on its bound
    out = fit_simple_tfv(pd.concat([a, b]), "biomasseM", "1", ["A", "B"], CFG).set_index("greco")
    assert out.loc["A", "shape_source"] == "stratum"
    assert out.loc["B", "shape_source"] == "species"
    assert out.loc["B", "b_50"] > 0.0101  # the species b is off the bound


def test_cr_linear():
    ages = np.arange(2, 111, 1.0)
    ser = _series(lambda t: chapman_richards(t, 100.0, 0.1, 2.0) + 1.0 * t, ages)
    b, c, _ = fit_vp([ser], b_lo=0.01, c_lo=1.0, linear=True)
    res = _vp_results(ser, b, c, linear=True)
    assert abs(res[0.5]["d"] - 1.0) < 0.1 and abs(b - 0.1) < 0.02
    sat = _series(lambda t: chapman_richards(t, 200.0, 0.05, 2.0), ages)
    b, c, _ = fit_vp([sat], b_lo=0.01, c_lo=1.0, linear=True)
    assert _vp_results(sat, b, c, linear=True)[0.5]["d"] < 0.02  # saturating data: no linear term


def test_cr_linear_quantiles_never_cross():
    """Data whose per-τ NNLS would cross (a rises, d falls with τ): a_τ and d_τ come out ordered."""
    ages = np.arange(2, 111, 1.0)
    pars = {0.25: (60.0, 1.6), 0.5: (100.0, 1.2), 0.75: (160.0, 0.6)}  # (a, d): unconstrained fits cross
    ser = [{"tau": t, "x": ages, "y": chapman_richards(ages, a, 0.08, 2.0) + d * ages,
            "ymax": float(np.max(chapman_richards(ages, a, 0.08, 2.0) + d * ages))} for t, (a, d) in pars.items()]
    res = _vp_results(ser[::-1], 0.08, 2.0, linear=True)  # input order must not matter
    a = [res[t]["params"][0] for t in TAUS]
    d = [res[t]["d"] for t in TAUS]
    assert np.all(np.diff(a) >= -1e-9) and np.all(np.diff(d) >= -1e-9)
    t = np.arange(0, 501.0)
    curves = np.array([a[i] * (1 - np.exp(-0.08 * t)) ** 2.0 + d[i] * t for i in range(3)])
    assert np.all(np.diff(curves, axis=0) >= -1e-6)
    ok = [{"tau": tt, "x": ages, "y": f * (chapman_richards(ages, 100.0, 0.08, 2.0) + ages),
           "ymax": float(np.max(f * (chapman_richards(ages, 100.0, 0.08, 2.0) + ages)))}
          for tt, f in zip(TAUS, (0.8, 1.0, 1.2))]
    r2 = _vp_results(ok, 0.08, 2.0, linear=True)  # already ordered data: unconstrained optimum recovered
    np.testing.assert_allclose([r2[tt]["d"] for tt in TAUS], [0.8, 1.0, 1.2], rtol=1e-6)


def test_best_form_per_stratum():
    """best: CR + linear where the data keep rising, CR where they saturate."""
    sat = _frame(lambda t: chapman_richards(t, 200.0, 0.05, 2.0), "A", noise=0.01)
    rising = _frame(lambda t: chapman_richards(t, 100.0, 0.1, 2.0) + 1.5 * t, "B", noise=0.01)
    cfg = {**CFG, "simple": {**CFG["simple"], "curve_form": "best"}}
    out = fit_simple_tfv(pd.concat([sat, rising]), "biomasseM", "1", ["A", "B"], cfg).set_index("greco")
    assert out.loc["A", "curve_form"] == "cr" and out.loc["B", "curve_form"] == "cr_linear"
    assert out.loc["B", "aic_crl"] < out.loc["B", "aic_cr"] - 2
    assert (out["form_rule"] == "best").all()


def test_c_fixed():
    f = _frame(lambda t: chapman_richards(t, 200.0, 0.05, 2.0), noise=0.01)
    cfg = {**CFG, "simple": {**CFG["simple"], "c_fixed": 3.0}}
    out = fit_simple_tfv(f, "biomasseM", "1", ["A"], cfg)
    np.testing.assert_allclose(out[["c_25", "c_50", "c_75"]].to_numpy(float), 3.0)
    assert float(out["c_fixed"].iloc[0]) == 3.0


def test_mono_family():
    """a (1 + c e^{−bt}) with −1 ≤ c < 0: parameters recovered, c = −1 equals CR with c = 1."""
    t = np.arange(0, 200.0)
    np.testing.assert_allclose(agb(t, 150.0, 0.04, -1.0), agb(t, 150.0, 0.04, 1.0))
    assert np.isclose(agb(0.0, 150.0, 0.04, -0.7), 45.0)
    f = _frame(lambda t: 150.0 * (1 - 0.7 * np.exp(-0.04 * t)), noise=0.005)
    cfg = {**CFG, "simple": {**CFG["simple"], "curve_family": "mono"}}
    out = fit_simple_tfv(f, "biomasseM", "1", ["A"], cfg).iloc[0]
    assert out["curve_family"] == "mono" and out["form"].startswith("a(tau)*(1+c")
    assert abs(out["c_50"] + 0.7) < 0.05 and abs(out["b_50"] - 0.04) < 0.005 and abs(out["a_50"] - 150.0) < 5
    assert np.isfinite(out["t75_50"]) and np.isclose(out["AGB80_50"], agb(80.0, 150.0, 0.04, -0.7), rtol=0.03)
    lin = fit_simple_tfv(f, "biomasseM", "1", ["A"], {**cfg, "simple": {**cfg["simple"], "curve_form": "cr_linear"}})
    assert (lin[["c_25", "c_50", "c_75"]] < 0).all(axis=None) and (lin[["c_50"]] >= -1).all(axis=None)


def test_logistic_family():
    """a / (1 + c e^{−bt}): parameters recovered; family carried in the row and used by the metrics."""
    from lib.fit.curves import row_family
    fun = lambda t: 180.0 / (1 + 20.0 * np.exp(-0.08 * t))  # noqa: E731
    f = _frame(fun, noise=0.005)
    cfg = {**CFG, "simple": {**CFG["simple"], "curve_family": "logistic"}}
    out = fit_simple_tfv(f, "biomasseM", "1", ["A"], cfg).iloc[0]
    assert row_family(out) == "logistic" and out["form"].startswith("a(tau)/(1+c")
    assert abs(out["b_50"] - 0.08) < 0.01 and abs(np.log(out["c_50"] / 20.0)) < 0.2 and abs(out["a_50"] - 180) < 5
    m = metrics(*row_params(out), family="logistic")
    assert np.isclose(m["AGB80"], out["AGB80_50"]) and np.isclose(m["AGB80"], fun(80.0), rtol=0.02)
    assert np.isclose(agb(m["t75"], *row_params(out), family="logistic"), 0.75 * m["AGB80"], rtol=1e-6)


def test_c_max():
    """simple.c_max caps c in both fit paths (CR: fit_quantiles; CR + linear: variable projection)."""
    f = _frame(lambda t: chapman_richards(t, 200.0, 0.12, 15.0), noise=0.005)
    for form in ("cr", "cr_linear"):
        for c_max, expect_cap in ((5.0, True), (20.0, False)):
            cfg = {**CFG, "simple": {**CFG["simple"], "curve_form": form, "c_max": c_max}}
            c = float(fit_simple_tfv(f, "biomasseM", "1", ["A"], cfg)["c_50"].iloc[0])
            assert c <= c_max + 1e-6
            assert np.isclose(c, c_max, rtol=1e-3) if expect_cap else c > 10.0


def test_curve_metrics():
    m = metrics(200.0, 0.05, 2.0)
    assert np.isclose(m["R30"], agb(30.0, 200.0, 0.05, 2.0) / 30.0)
    assert np.isclose(m["AGB80"], 200.0 * (1 - np.exp(-4.0)) ** 2)
    assert np.isclose(agb(m["t75"], 200.0, 0.05, 2.0), 0.75 * m["AGB80"], rtol=1e-8)
    ml = metrics(100.0, 0.1, 2.0, 1.0)  # the linear term is d·t, not a constant
    assert np.isclose(ml["AGB80"], 100.0 * (1 - np.exp(-8.0)) ** 2 + 80.0)
    assert np.isclose(agb(ml["t75"], 100.0, 0.1, 2.0, 1.0), 0.75 * ml["AGB80"], rtol=1e-8)
    assert np.isclose(metrics(200.0, 0.05, 2.0, scale=0.5)["AGB80"], m["AGB80"] / 2)
    assert np.isnan(metrics(np.nan, 0.05, 2.0)["R30"]) and np.isnan(metrics(200.0, 0.0, 2.0)["t75"])
    row = pd.Series({"a_50": 100.0, "b_50": 0.1, "c_50": 2.0, "d_50": np.nan})
    assert row_params(row) == (100.0, 0.1, 2.0, 0.0)


def test_series_metrics_match_curve():
    t = np.arange(0.0, 200.01, 0.01)
    m, s = metrics(200.0, 0.05, 2.0), series_metrics(t, agb(t, 200.0, 0.05, 2.0))
    for k in m:
        assert np.isclose(m[k], s[k], rtol=1e-3)
    nm = nfi_metrics(np.array([5.0, 15, 25, 35, 45, 55, 80]), np.array([5.0, 20, 40, 60, 75, 85, 100]))
    assert np.isclose(nm["AGB80"], 100.0) and np.isclose(nm["R30"], 50.0 / 30.0)
    assert np.isclose(nm["t75"], 45.0)  # 75 % of 100 reached at the 45-yr class (75)


def test_bootstrap_draw_keeps_form():
    f = _frame(lambda t: chapman_richards(t, 100.0, 0.1, 2.0) + 1.5 * t, noise=0.02)
    from lib.fit.preprocess import filter_tfv_greco
    filt = filter_tfv_greco(f, "biomasseM", "1", "A")
    rng = np.random.default_rng(0)
    sample = filt.iloc[rng.integers(0, len(filt), len(filt))]
    row = _draw_row(fit_draw(sample, "biomasseM", CFG, linear=True))
    assert row is not None and row["d_50"] > 1.0 and abs(row["AGB80_50"] - metrics(100.0, 0.1, 2.0, 1.5)["AGB80"]) < 15
    cr = _draw_row(fit_draw(sample, "biomasseM", CFG, linear=False))
    assert cr["d_50"] == 0.0 and cr["c"] >= 1.0 - 1e-9
    fixed = _draw_row(fit_draw(sample, "biomasseM", CFG, linear=True, fixed_bc=(0.1, 2.0)))
    assert fixed["b"] == 0.1 and fixed["c"] == 2.0
    draws = pd.DataFrame([{"TFV": "1", "greco": "A", "draw": i, "ok": True, **row} for i in range(3)])
    curves = pd.DataFrame([{"TFV": "1", "greco": "A", "gap_filled": 0, "fill_source": None,
                            **{k: row[k] for k in ("a_25", "a_50", "a_75", "d_25", "d_50", "d_75")},
                            "b_50": row["b"], "c_50": row["c"]}])
    unc = summarise(draws, curves)
    assert {"R30_se_fit", "AGB80_sd_total", "t75_q75_combined"} <= set(unc.columns)
    assert unc["AGB80_sd_spread"].iloc[0] > 0


def test_delta_g_draws_match_table():
    """Δ_G draws come from the same streams as the table bootstrap; group TFVs share their draws."""
    rows = [("100", g, 500, dg, 0.5, 0.5) for g, dg in zip("ABCD", (-10.0, -12.0, -20.0, -15.0))]
    rows += [("111", g, 500, dg, 0.5, 0.5) for g, dg in zip("ABC", (10.0, 15.0, 7.0))]
    rows += [("6", g, 500, dg, 0.5, 0.5) for g, dg in zip("AB", (-5.0, -7.0))]  # < 3 strata → group
    strata = pd.DataFrame(rows, columns=["TFV", "greco", "n_efda", "delta_G", "rise_left", "rise_right"])
    cfg = {"simple": {"delta_g_min_pixels": 300, "delta_g_min_rise": 0.1, "delta_g_min_strata": 3,
                      "delta_g_group_tfv": [111], "delta_g_n_boot": 500}}
    t = delta_g_species_table(cfg, strata)[0].set_index("TFV")
    d = delta_g_draws(cfg, strata, 500)
    by = {k: v.sort_values("draw")["delta_G"].to_numpy() for k, v in d.groupby("TFV")}
    assert len(by["100"]) == 500
    assert np.isclose(by["100"].std(ddof=1), t.loc["100", "delta_G_se_boot"])
    assert np.array_equal(by["111"], by["6"])  # same group value → same draws
    assert by["100"].min() >= -20.0 and by["100"].max() <= -10.0  # medians stay within the strata values


def test_bootstrap_pair_delta_g():
    """Zero Δ_G offsets reproduce the fixed-Δ_G draws; a shift moves only GAMI ages."""
    f = _frame(lambda t: chapman_richards(t, 100.0, 0.05, 2.0), noise=0.02)
    central = {"TFV": "1", "greco": "A", "curve_form": "cr", "shape_source": "stratum"}
    fixed = bootstrap_pair(f, "biomasseM", central, CFG, n_boot=4, seed=3)
    zero = bootstrap_pair(f, "biomasseM", central, CFG, n_boot=4, seed=3, dg_offsets=np.zeros(4))
    cols = ["a_50", "b", "c", "AGB80_50"]
    assert np.allclose(fixed[cols].to_numpy(float), zero[cols].to_numpy(float))
    assert (zero["dG_offset"] == 0).all() and "dG_offset" not in fixed
    older = bootstrap_pair(f, "biomasseM", central, CFG, n_boot=4, seed=3, dg_offsets=np.full(4, 15.0))
    assert (older["AGB80_50"] < fixed["AGB80_50"]).all()  # GAMI biomass at older ages → slower curve
    curves = pd.DataFrame([{"TFV": "1", "greco": "A", "gap_filled": 0, "fill_source": None,
                            **{k: fixed[k].iloc[0] for k in ("a_25", "a_50", "a_75", "d_25", "d_50", "d_75")},
                            "b_50": fixed["b"].iloc[0], "c_50": fixed["c"].iloc[0]}])
    unc = summarise_dg(older, curves)
    assert {"R30_se_fit_dG", "AGB80_sd_total_dG", "t75_ci95_hi_fit_dG", "boot_n_dG"} <= set(unc.columns)
    assert not any(c.startswith("a_se") or c.endswith("_fit") for c in unc.columns)


def test_block_bootstrap_partition():
    """Spatial block bootstrap: CIs bracket the point, keys present, relabelled copies."""
    from lib.variance.twoway import TwoWay, block_bootstrap_both
    rng = np.random.default_rng(3)
    sp = np.repeat(np.arange(8), 12)
    reg = np.tile(np.arange(12), 8)
    y = rng.normal(0, 1, 8)[sp] + 0.5 * rng.normal(0, 1, 12)[reg] + rng.normal(0, 0.3, len(sp))
    pt = TwoWay(sp, reg).partition(y)
    out = block_bootstrap_both(y, sp, reg, blocks=reg // 3, n_boot=50, seed=1)
    for tag in ("blk", "pig"):
        assert out[f"n_blocks_{tag}"] == 4
        for k in ("unique_species", "unique_region", "oneway_species", "shared"):
            lo, hi = out[f"{k}_{tag}_lo"], out[f"{k}_{tag}_hi"]
            assert lo <= pt[k] <= hi, (tag, k, lo, pt[k], hi)
    assert block_bootstrap_both(y, sp, reg, blocks=reg // 3, n_boot=0) == {}
