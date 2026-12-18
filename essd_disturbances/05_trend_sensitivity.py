#!/usr/bin/env python3
"""Sensitivity of disturbance trends and 2020 levels to the trend-fitting choices.

Variants (02 re-run each time, written as ``sens_trends_<tag>.csv`` in output_dir):
  * ``min_years_ser`` ∈ {8, 10, 12}       (start 1999)
  * ``year_start``    ∈ {1999, 2000, 2001} (min_years 10; the Dec-1999 storms fall in
                                             the 2000 band)
  * window ``2000–2022`` (min_years 10): leaves out 1999 and the two most recent years
  each under the published per-agent ``level_mode`` (harvest = Sen line, natural =
  period mean) and the single modes ``sen_line``, ``significant_line``, ``period_mean``.
``--full`` runs the whole min_years × year_start grid instead.

Per variant and agent, ``trend_sensitivity.csv`` reports the forest-area-weighted
national 2020 rate, the national relative rate trend 100 × Σw·slope / Σw·level, and the
number / forest-area share of cells with a significant trend (after FDR).

``national_series_trends.csv``: the national annual disturbed-area series per agent
(sum of the patches table over strata, no cell-level model), tested directly with
Hamed–Rao and the classic Mann–Kendall test, Sen slope in % of the series mean per year,
and a block-permutation test of the Sen slope (blocks of 3 and 5 years shuffled under
"no trend", ``lib.trends.national.block_permutation_sen``), for each window. Longer
blocks allow for more serial dependence but lose power (n = 26). This is the robustness check for the national trend claims.

``trend_sensitivity_thin_series.csv``: series with 1 … min_years_ser − 1 disturbed years
get their period mean as 2020 level and no trend test, which would flatten a disturbance
regime that starts late. From the published trends table, their level is replaced by the
mean of 2016–year_end and of 2018–2022 (and by the larger of each and the period mean, an
upper bound) and by their Sen line at 2020; the national 2020 rate is recomputed, and their
least-squares slopes are added to the national trend
(``lib.trends.national.thin_series_sensitivity``).

Example::

  python3 05_trend_sensitivity.py
  python3 05_trend_sensitivity.py --full
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.raster.patches import patches_variant_path
from lib.config import load_config, output_path
from lib.levels import (
    DEFAULT_LEVEL_MODE,
    LEVEL_MODES,
    _fitted_or_fallback,
    level_mode_label,
    x_mean_column,
)
from lib.trends.mann_kendall import MK_TESTS, sen_slope_xy
from lib.trends.national import (
    block_permutation_sen,
    national_annual_series,
    stratum_annual_areas,
    thin_series_sensitivity,
)
from lib.trends.pipeline import fit_trends


def national_summary(trends: pd.DataFrame, *, year_start: int, level_mode) -> pd.DataFrame:
    """National rate, relative trend and significant share per agent from one trends table."""
    rows = []
    for agent, g in trends.groupby("agent"):
        level, _, slope, _, _ = _fitted_or_fallback(
            g["trend_disturbance_rate"], g["intercept_disturbance_rate"],
            g["slope_disturbance_rate"], g["intercept_std_disturbance_rate"],
            g["slope_std_disturbance_rate"], g["mean_disturbance_rate"],
            g["mean_std_disturbance_rate"], x_mean_column(g, "disturbance_rate"),
            year_start=year_start, invalid_below=0.0, fallback_floor=0.0,
            level_mode=level_mode, agent=g["agent"],
        )
        w = pd.to_numeric(g["total_area"], errors="coerce").fillna(0).to_numpy()
        sig = g["trend_disturbance_rate"].astype(str).ne("no trend").to_numpy()
        lvl = float(np.sum(w * level))
        rows.append({
            "agent": agent,
            "rate_2020_pct": 100.0 * lvl / w.sum(),
            "rate_trend_pct_of_2020_per_yr": 100.0 * float(np.sum(w * slope)) / lvl if lvl > 0 else np.nan,
            "n_cells": len(g),
            "n_significant": int(sig.sum()),
            "area_share_significant_pct": 100.0 * float(w[sig].sum()) / w.sum(),
        })
    return pd.DataFrame(rows)


def national_series_trends(cfg: dict, windows: list[tuple[int, int]],
                           n_perm: int = 2000) -> pd.DataFrame:
    """Trend tests on the national annual disturbed-area series (zero years included)."""
    series = national_annual_series(cfg, min(w[0] for w in windows), max(w[1] for w in windows))
    seed = int(cfg.get("seed", 0))
    rows = []
    for agent in series.columns:
        for ys, ye in windows:
            y = series.loc[ys:ye, agent].to_numpy(dtype=float) * 1e3  # Mha → kha
            x = np.arange(ys, ye + 1, dtype=float)
            m = float(y.mean())
            slope, _ = sen_slope_xy(x, y)
            row = {
                "agent": agent, "year_start": ys, "year_end": ye, "mean_kha_per_yr": m,
                "sen_slope_kha_per_yr": slope,
                "sen_slope_pct_of_mean_per_yr": 100.0 * slope / m if m > 0 else np.nan,
            }
            for name, fn in MK_TESTS.items():
                r = fn(y)
                row[f"p_{name}"] = float(r.p)
                row[f"trend_{name}"] = r.trend if np.isfinite(r.p) else "no trend"
            for block in (3, 5):  # 5 = calibrated default; 3 = ⌈n^(1/3)⌉, more power
                bp = block_permutation_sen(x, y, block=block, n_perm=n_perm, seed=seed)
                row[f"p_block_permutation_{block}y"] = bp["p_block_permutation"]
            rows.append(row)
    return pd.DataFrame(rows)


THIN_ONSET_YEAR = 2015  # "late onset": ≥ half of a series' disturbance from this year on


def thin_series_check(cfg: dict) -> pd.DataFrame:
    """Recent-onset check of the series too thin for a trend test, on the published trends."""
    ys, ye = int(cfg["year_start"]), int(cfg["year_end"])
    trends = pd.read_csv(output_path(cfg, "trends"))
    annual = stratum_annual_areas(cfg, ys, ye)
    windows = {f"mean_2016_{ye}": (2016, ye), "mean_2018_2022": (2018, 2022)}
    return thin_series_sensitivity(trends, annual, min_years=int(cfg["min_years_ser"]),
                                   windows=windows, onset_year=THIN_ONSET_YEAR)


def run(
    base: dict,
    *,
    min_years: list[int] = (8, 10, 12),
    year_starts: list[int] = (1999, 2000, 2001),
    end_windows: list[tuple[int, int]] = ((2000, 2022),),
    full: bool = False,
    series_only: bool = False,
    fdr_levels: list[float] = (0.01, 0.05, 0.1),
    dnbr_levels: list[float] = (0.10, 0.27, 0.44),
) -> Path:
    """National-series tests, then 02 per variant; returns the last CSV written."""
    out_dir = Path(base["output_dir"]).expanduser()

    ref_end = int(base["year_end"])
    windows = [(ys, ref_end) for ys in sorted(year_starts)] + [tuple(w) for w in end_windows]
    series = national_series_trends(base, windows)
    series_path = out_dir / "national_series_trends.csv"
    series.to_csv(series_path, index=False)
    print(series.round(3).to_string(index=False))
    print(f"Wrote {series_path}")

    thin = thin_series_check(base)
    thin_path = out_dir / "trend_sensitivity_thin_series.csv"
    thin.to_csv(thin_path, index=False)
    print(thin.round(3).to_string(index=False))
    print(f"Wrote {thin_path}")
    if series_only:
        return series_path

    ref_start, ref_min = int(base["year_start"]), int(base["min_years_ser"])
    ref_fdr = float(base.get("trend_fdr", 0.05))
    if full:
        grid = [(ys, ref_end, my, ref_fdr, None) for ys in year_starts for my in min_years]
    else:
        grid = [(ref_start, ref_end, my, ref_fdr, None) for my in min_years]
        grid += [(ys, ref_end, ref_min, ref_fdr, None) for ys in year_starts if ys != ref_start]
    grid += [(int(ys), int(ye), ref_min, ref_fdr, None) for ys, ye in end_windows]
    grid += [(ref_start, ref_end, ref_min, float(a), None) for a in fdr_levels if float(a) != ref_fdr]
    # ΔNBR: patches rebuilt with 01 --min-dnbr (latest-event filter), same window and rules
    grid += [(ref_start, ref_end, ref_min, ref_fdr, float(t)) for t in dnbr_levels]
    ref_key = (ref_start, ref_end, ref_min, ref_fdr, None)

    tables, stratum_tables, fits = [], [], {}
    for ys, ye, my, alpha, thr in grid:
        # Levels are recomputed from one fit per (window, min_years, FDR level, ΔNBR): the
        # fit does not depend on level_mode.
        tag = f"ys{ys}_ye{ye}_my{my}_fdr{alpha:g}".replace(".", "p")
        cfg = copy.deepcopy(base)
        cfg["year_start"], cfg["year_end"], cfg["min_years_ser"] = ys, ye, my
        cfg["trend_fdr"] = alpha
        if thr is not None:
            patches = dnbr_patches_path(base, thr)
            if not patches.is_file():
                raise FileNotFoundError("Build it first: 01_build_patches.py --all-variants")
            cfg["patches_parquet"] = str(patches)
            tag += f"_dnbr{int(round(thr * 100)):02d}"
        cfg["outputs"] = {**cfg["outputs"], "trends": f"sens_trends_{tag}.csv"}
        print(f"--- {tag}", flush=True)
        trends = pd.read_csv(fit_trends(cfg))
        fits[(ys, ye, my, alpha, thr)] = trends
        for mode in (DEFAULT_LEVEL_MODE, *LEVEL_MODES):
            nat = national_summary(trends, year_start=ys, level_mode=mode)
            nat.insert(0, "level_mode", level_mode_label(mode))
            nat.insert(0, "min_dnbr", np.nan if thr is None else thr)
            nat.insert(0, "trend_fdr", alpha)
            nat.insert(0, "min_years_ser", my)
            nat.insert(0, "year_end", ye)
            nat.insert(0, "year_start", ys)
            tables.append(nat)

    # Differences against the reference variant (published windows, min_years and FDR):
    # national rate and trend, and each stratum's 2020 rate and trend label.
    ref_trends = fits[ref_key]
    ref_nat = {level_mode_label(m): national_summary(ref_trends, year_start=ref_start, level_mode=m)
               for m in (DEFAULT_LEVEL_MODE, *LEVEL_MODES)}
    table = pd.concat(tables, ignore_index=True)
    table["diff_rate_2020_pct_vs_ref"] = np.nan
    table["diff_trend_pct_vs_ref"] = np.nan
    for i, row in table.iterrows():
        r = ref_nat[row["level_mode"]].set_index("agent").loc[row["agent"]]
        table.loc[i, "diff_rate_2020_pct_vs_ref"] = row["rate_2020_pct"] - r["rate_2020_pct"]
        table.loc[i, "diff_trend_pct_vs_ref"] = (
            row["rate_trend_pct_of_2020_per_yr"] - r["rate_trend_pct_of_2020_per_yr"]
        )
    path = out_dir / "trend_sensitivity.csv"
    table.to_csv(path, index=False)
    print(table.round(3).to_string(index=False))
    print(f"Wrote {path}")

    ref_s = _stratum_table(ref_trends, ref_key)
    for key, trends in fits.items():
        ys, ye, my, alpha, thr = key
        st = _stratum_table(trends, key)
        stratum_tables.append(st.merge(
            ref_s[["TFV", "ser", "agent", "rate_2020", "trend_label"]].rename(columns={
                "rate_2020": "ref_rate_2020", "trend_label": "ref_trend_label"}),
            on=["TFV", "ser", "agent"], how="outer", indicator=False,
        ).assign(
            diff_rate_2020=lambda d: d["rate_2020"] - d["ref_rate_2020"],
            trend_changed=lambda d: d["trend_label"] != d["ref_trend_label"],
        ))
    strata = pd.concat(stratum_tables, ignore_index=True)
    spath = out_dir / "trend_sensitivity_by_stratum.csv"
    strata.to_csv(spath, index=False)
    print(f"Wrote {spath}")
    return path


def dnbr_patches_path(cfg: dict, thr: float) -> Path:
    """Patch file written by 01 --min-dnbr or --all-variants."""
    return patches_variant_path(cfg, "split", thr)


def _stratum_table(trends: pd.DataFrame, key: tuple) -> pd.DataFrame:
    """Per stratum (TFV × SER × agent): published 2020 rate and trend label for one variant."""
    ys, ye, my, alpha, thr = key
    keep = ["TFV", "ser", "agent", "disturbance_rate_2020", "trend_disturbance_rate",
            "slope_type_disturbance_rate", "total_area"]
    t = trends[[c for c in keep if c in trends.columns]].copy()
    t = t.rename(columns={"disturbance_rate_2020": "rate_2020", "trend_disturbance_rate": "trend_label",
                          "slope_type_disturbance_rate": "slope_type"})
    t.insert(0, "min_dnbr", np.nan if thr is None else thr)
    t.insert(0, "trend_fdr", alpha)
    t.insert(0, "min_years_ser", my)
    t.insert(0, "year_end", ye)
    t.insert(0, "year_start", ys)
    return t


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--min-years", type=int, nargs="+", default=[8, 10, 12])
    p.add_argument("--year-starts", type=int, nargs="+", default=[1999, 2000, 2001])
    p.add_argument("--end-windows", nargs="*", default=["2000-2022"],
                   help="Extra START-END windows (min_years from config; none to skip)")
    p.add_argument("--full", action="store_true", help="Full min_years × year_start grid")
    p.add_argument("--series-only", action="store_true", help="Only the national-series tests and the thin-series check")
    p.add_argument("--dnbr", type=float, nargs="*", default=[0.10, 0.27, 0.44],
                   help="ΔNBR thresholds for the patch filter (needs 01 --all-variants first)")
    p.add_argument("--fdr", type=float, nargs="+", default=[0.01, 0.05, 0.1],
                   help="Benjamini–Hochberg FDR levels (the config trend_fdr is the reference)")
    args = p.parse_args()

    base = load_config(args.config)
    end_windows = [tuple(int(v) for v in w.split("-")) for w in args.end_windows]
    run(base, min_years=args.min_years, year_starts=args.year_starts,
        end_windows=end_windows, full=args.full, series_only=args.series_only,
        fdr_levels=args.fdr, dnbr_levels=args.dnbr or [])


if __name__ == "__main__":
    main()
