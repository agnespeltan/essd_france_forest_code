"""Bootstrap uncertainty of the growth curves.

For each fitted (not gap-filled) TFV × GRECO, the stratum's age points (EFDA and Δ_G-shifted
GAMI) are resampled with replacement — the 25th / 50th / 75th AGB percentiles of one age stay
together — and refit with the stratum's central form (``curve_form`` of the curves CSV: CR or
CR + linear, no re-selection per draw; same c bound or fixed c, same tail trim). A stratum whose
central fit took its TFV shape (``shape_source`` = species) keeps that (b, c) and refits a (and d).
Each draw is one consistent set of three quantile curves.

Two kinds of uncertainty are kept apart:

* **fit** (σ_fit): spread of the bootstrap draws of the q50 curve — how well the
  typical curve of the stratum is known. Used for comparisons between strata (η²).
* **spread** (σ_spread): between-stand AGB variability, (q75 − q25) / 1.349 of the
  central curves.
* **total**: σ_total = √(σ_fit² + σ_spread²); and an empirical "combined" 25/75 %
  from drawing, in each bootstrap draw, one stand value
  q50 + z·(q75 − q25)/1.349 with z ~ N(0, 1), using that draw's own curves.

**Δ_G** (``with_delta_g``): a second set of draws that also redraws the TFV's Δ_G in each draw
(stratum bootstrap of the TFV median, ``lib.fit.age_shifts.delta_g_draws``; draw i of a TFV is
shared by all its GRECOs) and shifts the GAMI ages by Δ_G(i) − Δ_G(central). The age-point
resample of draw i is the same as without Δ_G, so the difference is the Δ_G part. Summaries get
the suffix ``_dG`` (``R30_se_fit_dG`` …) and stay apart from the fit-only columns: the age map
uses the same Δ_G, so a user combining it with these curves must count Δ_G once.

Metrics (R30, AGB80, t75; ``lib.fit.curves``) are in dry biomass (as the curve parameters);
multiply R30 / AGB80 by the carbon fraction for MgC.
"""

from __future__ import annotations

import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any

import numpy as np
import pandas as pd

from lib.constants import FIT_QUANTILES, TARGET_COLUMN_PREFIX
from lib.fit.chapman_richards import b_min_setting, build_series, fit_quantiles, trim_settings, _bounds_for_target
from lib.fit.curves import METRICS, metrics
from lib.fit.preprocess import filter_tfv_greco
from lib.fit.simple import _vp_results, fit_vp, simple_settings
from lib.raster_stats.common import normalize_tfv_label

QS = tuple(int(round(100 * q)) for q in FIT_QUANTILES)  # (25, 50, 75)
IQR_TO_SD = 1.349  # IQR of a normal distribution in units of σ


def _draw_row(res: dict[float, dict[str, Any]]) -> dict[str, float] | None:
    if len(res) != len(FIT_QUANTILES):
        return None
    out: dict[str, float] = {}
    for tau, r in res.items():
        a, b, c = r["params"]
        d = float(r.get("d", 0.0))
        q = int(round(100 * tau))
        out[f"a_{q}"], out[f"d_{q}"] = a, d
        out["b"], out["c"] = b, c
        for m, v in metrics(a, b, c, d).items():
            out[f"{m}_{q}"] = v
    return out


def fit_draw(sample: pd.DataFrame, target: str, cfg: dict[str, Any], linear: bool,
             fixed_bc: tuple[float, float] | None = None) -> dict[float, dict[str, Any]]:
    """Refit one resampled stratum with a given form (same settings as the central fit)."""
    st = simple_settings(cfg)
    trim, b_min = trim_settings(cfg), b_min_setting(cfg)
    b_lo = float(b_min) if b_min is not None else _bounds_for_target(target)[0][1] / 10.0
    trim_on = "age_raw" if "age_raw" in sample.columns else None
    series = build_series(sample, target, FIT_QUANTILES, trim=trim, trim_on=trim_on)
    if len(series) < 2:
        return {}
    if fixed_bc is not None:
        return _vp_results(series, *fixed_bc, linear)
    c_fixed = st.get("c_fixed")
    if linear or c_fixed is not None:
        c_lo, c_hi = (float(c_fixed),) * 2 if c_fixed is not None else (float(st["c_min"]), float(st["c_max"]))
        b, c, _ = fit_vp([series], b_lo=b_lo, c_lo=c_lo, c_hi=c_hi, linear=linear)
        return _vp_results(series, b, c, linear)
    return fit_quantiles(sample, target, FIT_QUANTILES, trim=trim, b_min=b_min, c_min=float(st["c_min"]),
                         c_max=float(st["c_max"]), trim_on=trim_on)


def bootstrap_pair(
    df: pd.DataFrame,
    target: str,
    central: dict[str, Any],
    cfg: dict[str, Any],
    *,
    n_boot: int,
    seed: int,
    dg_offsets: np.ndarray | None = None,
) -> pd.DataFrame:
    """All bootstrap draws for one stratum (long table; empty if not fittable).

    ``central``: the stratum's row of the curves CSV (TFV, greco, curve_form, shape_source, b_50, c_50).
    ``dg_offsets``: per draw, Δ_G(draw) − Δ_G(central) added to the GAMI ages (None: Δ_G fixed);
    GAMI points pushed to age ≤ 0 are left out of that draw."""
    tfv, greco = str(central["TFV"]), central["greco"]
    filt = filter_tfv_greco(df, target, tfv, greco)
    if filt.empty or int(filt["total_age_points"].iloc[0]) < 3:
        return pd.DataFrame()
    linear = central.get("curve_form") == "cr_linear"
    fixed_bc = (float(central["b_50"]), float(central["c_50"])) if central.get("shape_source") == "species" else None
    # Stable per-stratum seed so results do not depend on worker scheduling.
    rng = np.random.default_rng([seed, zlib.crc32(f"{tfv}|{greco}".encode())])
    n = len(filt)
    is_gami = filt["source"].eq("gami").to_numpy()
    rows = []
    for i in range(n_boot):
        idx = rng.integers(0, n, n)  # same resample with or without Δ_G draws
        sample = filt.iloc[idx]
        if dg_offsets is not None and dg_offsets[i] != 0.0:
            age = sample["age"].to_numpy(float) + np.where(is_gami[idx], float(dg_offsets[i]), 0.0)
            sample = sample.assign(age=age).loc[age > 0]
        try:
            row = _draw_row(fit_draw(sample, target, cfg, linear, fixed_bc))
        except Exception:  # noqa: BLE001 - a failed draw is recorded as missing
            row = None
        rec = {"draw": i, "ok": row is not None, **(row or {})}
        if dg_offsets is not None:
            rec["dG_offset"] = float(dg_offsets[i])
        rows.append(rec)
    out = pd.DataFrame(rows)
    out.insert(0, "greco", greco)
    out.insert(0, "TFV", tfv)
    return out


def run_bootstrap(
    cfg: dict[str, Any],
    df: pd.DataFrame,
    strata: list[dict[str, Any]],
    *,
    n_boot: int = 200,
    seed: int = 0,
    target_key: str = "agb",
    dg_draws: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """``strata``: central curve rows (dicts) of the fitted strata. ``dg_draws``: Δ_G draws
    (TFV, draw, delta_G from ``delta_g_draws``) to redraw Δ_G in every draw; None keeps it fixed."""
    target = TARGET_COLUMN_PREFIX[target_key]
    workers = int(cfg.get("workers", 4))
    offsets: dict[str, np.ndarray] = {}
    if dg_draws is not None:
        for tfv, d in dg_draws.groupby(dg_draws["TFV"].map(normalize_tfv_label)):
            offsets[tfv] = d.sort_values("draw")["delta_G"].to_numpy(float)[:n_boot]
    print(f"Bootstrap: {len(strata)} strata × B={n_boot}, workers={workers}"
          + (", Δ_G redrawn" if dg_draws is not None else ""))
    frames = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for r in strata:
            off = None
            if dg_draws is not None:
                tfv = normalize_tfv_label(r["TFV"])
                d = offsets.get(tfv)
                if d is None or len(d) < n_boot:
                    raise ValueError(f"no {n_boot} Δ_G draws for TFV {tfv}")
                off = d - float(r["delta_G"])  # delta_G of the curve row = the Δ_G applied in the fit
            futs[ex.submit(bootstrap_pair, df, target, r, cfg, n_boot=n_boot, seed=seed, dg_offsets=off)] = (
                r["TFV"], r["greco"])
        for k, fut in enumerate(as_completed(futs), start=1):
            r = fut.result()
            if not r.empty:
                frames.append(r)
            if k % 10 == 0 or k == len(futs):
                print(f"  {k}/{len(futs)}", flush=True)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def summarise_dg(draws: pd.DataFrame, curves: pd.DataFrame, *, seed: int = 1) -> pd.DataFrame:
    """``summarise`` of the Δ_G-redrawn draws: metric columns with the suffix ``_dG``
    (``R30_se_fit_dG``, ``R30_ci95_lo_fit_dG``, ``R30_sd_total_dG``, ``R30_q25_combined_dG`` …)."""
    s = summarise(draws, curves, seed=seed)
    keep = [c for c in s.columns if any(c.startswith(f"{m}_") for m in METRICS) and "sd_spread" not in c]
    return s[["TFV", "greco", "boot_n", *keep]].rename(columns={"boot_n": "boot_n_dG", **{c: f"{c}_dG" for c in keep}})


def summarise(draws: pd.DataFrame, curves: pd.DataFrame, *, seed: int = 1) -> pd.DataFrame:
    """Per-stratum uncertainty columns, aligned on ``curves`` (TFV, greco).

    Gap-filled rows copy the statistics of their donor (same TFV, GRECO =
    ``fill_source``) and get ``boot_source`` = that donor.
    """
    rng = np.random.default_rng(seed)
    ok = draws.loc[draws["ok"]].copy()
    ok["TFV"] = ok["TFV"].astype(str)
    ok["greco"] = ok["greco"].astype(str)
    stats = []
    for (tfv, greco), d in ok.groupby(["TFV", "greco"]):
        rec: dict[str, Any] = {"TFV": tfv, "greco": greco, "boot_n": len(d)}
        for q in QS:
            rec[f"a_se_{q}"] = float(d[f"a_{q}"].std(ddof=1))
            rec[f"d_se_{q}"] = float(d[f"d_{q}"].std(ddof=1))
        rec["b_se"] = float(d["b"].std(ddof=1))
        rec["c_se"] = float(d["c"].std(ddof=1))
        z = rng.standard_normal(len(d))
        for m in METRICS:
            v = d[f"{m}_50"].to_numpy(float)
            rec[f"{m}_se_fit"] = float(np.nanstd(v, ddof=1))
            rec[f"{m}_ci95_lo_fit"], rec[f"{m}_ci95_hi_fit"] = np.nanpercentile(v, [2.5, 97.5])
            width = np.abs(d[f"{m}_75"].to_numpy(float) - d[f"{m}_25"].to_numpy(float))
            comb = v + z * width / IQR_TO_SD
            rec[f"{m}_q25_combined"], rec[f"{m}_q75_combined"] = np.nanpercentile(comb, [25, 75])
        stats.append(rec)
    stats = pd.DataFrame(stats)

    for q in QS:
        if f"d_{q}" not in curves.columns:
            curves = curves.assign(**{f"d_{q}": 0.0})
    cur = curves[["TFV", "greco", "gap_filled", "fill_source", "a_25", "a_50", "a_75", "b_50", "c_50",
                  "d_25", "d_75"]].copy()
    cur["TFV"] = cur["TFV"].astype(str)
    cur["greco"] = cur["greco"].astype(str)
    cur["boot_source"] = np.where(cur["gap_filled"] == 0, cur["greco"], cur["fill_source"].astype(str))
    out = cur.merge(
        stats.rename(columns={"greco": "boot_source"}), on=["TFV", "boot_source"], how="left"
    )

    # Between-stand spread from the central quantile curves (σ ≈ IQR / 1.349).
    m25 = [metrics(a, b, c, d) for a, b, c, d in zip(out["a_25"], out["b_50"], out["c_50"], out["d_25"].fillna(0.0))]
    m75 = [metrics(a, b, c, d) for a, b, c, d in zip(out["a_75"], out["b_50"], out["c_50"], out["d_75"].fillna(0.0))]
    for m in METRICS:
        lo = np.array([x[m] for x in m25])
        hi = np.array([x[m] for x in m75])
        out[f"{m}_sd_spread"] = np.abs(hi - lo) / IQR_TO_SD
        out[f"{m}_sd_total"] = np.sqrt(out[f"{m}_se_fit"] ** 2 + out[f"{m}_sd_spread"] ** 2)

    cols = ["TFV", "greco", "boot_source", "boot_n", *[f"a_se_{q}" for q in QS], *[f"d_se_{q}" for q in QS],
            "b_se", "c_se"]
    for m in METRICS:
        cols += [f"{m}_se_fit", f"{m}_ci95_lo_fit", f"{m}_ci95_hi_fit",
                 f"{m}_sd_spread", f"{m}_sd_total", f"{m}_q25_combined", f"{m}_q75_combined"]
    return out[cols]
