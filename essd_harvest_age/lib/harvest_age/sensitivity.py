"""Harvest-age sensitivity checks (step 03).

* Tree weighting: the published stratum mean weights every harvested cored tree equally.
  The alternative weights each tree by its NFI weight W (stems ha⁻¹ it stands for), i.e.
  the mean per harvested stem. The cascade is rerun with it; results are forest-area-
  weighted means (national, direct cells, TFV groups).
* Regional gap filling: hold-out test. Each direct TFV×SER stratum (unshrunk) is predicted
  from its TFV×GRECO stratum without that SER's trees, and from the national TFV stratum
  without them. Bias, RMSE and the coverage of the 95 % interval from the sampling SEs alone
  and with the fill SD are reported.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lib.config import output_path, tfv_alias_pairs
from lib.constants import DICT_GROUP_TFVS, GAP_FILLED_SER
from lib.harvest_age.attach import between_var, build_harvest_age_cells, load_age_tables
from lib.harvest_age.shrink import leave_out_contrasts
from lib.strata import greco_of_ser

WEIGHTINGS = {"mean": "per tree (published)", "mean_w": "per harvested stem (W)"}
Z95 = 1.96


def _area_mean(df: pd.DataFrame) -> float:
    d = df.loc[df["mean_harvest_age"].notna() & (df["total_area"] > 0)]
    return float(np.average(d["mean_harvest_age"], weights=d["total_area"])) if len(d) else np.nan


def weighting_sensitivity(cfg: dict[str, Any]) -> pd.DataFrame:
    """Forest-area-weighted mean harvest age per tree weighting (national, direct, TFV groups)."""
    ages = load_age_tables(cfg)
    rows = []
    for col, label in WEIGHTINGS.items():
        cells = build_harvest_age_cells(cfg, ages=ages, mean_col=col)
        h = cells.loc[cells["agent"].eq("harvest")].copy()
        h["total_area"] = pd.to_numeric(h["total_area"], errors="coerce").fillna(0.0)
        levels = {"national": h, "direct cells only": h.loc[h["harvest_age_gap_filled"].eq(GAP_FILLED_SER)]}
        levels.update(dict(tuple(h.groupby(h["TFV"].astype(float).map(DICT_GROUP_TFVS)))))
        rows += [{"weighting": label, "level": k, "mean_harvest_age": _area_mean(d)} for k, d in levels.items()]
    out = pd.DataFrame(rows)
    ref = out.loc[out["weighting"] == WEIGHTINGS["mean"]].set_index("level")["mean_harvest_age"]
    out["diff_vs_published"] = out["mean_harvest_age"] - out["level"].map(ref)
    return out


def gap_fill_holdout(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold-out test of the GRECO and national fill on the direct TFV×SER strata.

    Returns (per-stratum table, summary per donor level). Tree-count means; the donor SE is
    s/√n; the fill SD is the spread of the other SERs (GRECO fill) or other GRECOs
    (national fill), without the held-out one; strata with < 2 peers take the median.
    """
    min_count = int(cfg["min_count"])
    alias_targets = {t for t, _ in tfv_alias_pairs(cfg)}
    ages = {k: v.loc[~v["TFV"].isin(alias_targets)] for k, v in load_age_tables(cfg).items()}
    ser, greco = ages["ser"], ages["greco"]

    cells = pd.concat([
        leave_out_contrasts(ser, table, keys, min_count).assign(donor=donor)
        for donor, keys, table in (("GRECO", ["TFV", "GRECO"], greco), ("national", ["TFV"], ages["tfv"]))
    ], ignore_index=True)
    direct = ser.loc[ser["count"] > min_count].assign(GRECO=lambda d: greco_of_ser(d["ser"]))

    def fill_sd(c: pd.Series) -> float:
        if c["donor"] == "GRECO":
            peers = direct.loc[(direct["TFV"] == c["TFV"]) & (direct["GRECO"] == c["GRECO"])
                               & (direct["ser"] != c["ser"])]
        else:
            peers = greco.loc[(greco["TFV"] == c["TFV"]) & (greco["count"] > min_count)
                              & (greco["GRECO"] != c["GRECO"])]
        return np.sqrt(between_var(peers["mean_harvest_age"], peers["mean_harvest_age_err"]))

    cells["fill_sd"] = cells.apply(fill_sd, axis=1)
    cells["fill_sd"] = cells["fill_sd"].fillna(cells.groupby("donor")["fill_sd"].transform("median"))
    cells = cells.drop(columns="n_trees").rename(columns={
        "mean": "observed", "mean_harvest_age_err": "observed_se", "count": "n_trees",
        "lo_mean": "predicted", "lo_se": "predicted_se", "lo_n": "donor_n_trees"})
    cells["error"] = cells["observed"] - cells["predicted"]
    base = cells["observed_se"] ** 2 + cells["predicted_se"] ** 2
    cells["z_sampling"] = cells["error"] / np.sqrt(base)
    cells["z_total"] = cells["error"] / np.sqrt(base + cells["fill_sd"] ** 2)
    cells = cells[["TFV", "ser", "GRECO", "donor", "observed", "observed_se", "n_trees", "predicted",
                   "predicted_se", "donor_n_trees", "fill_sd", "error", "z_sampling", "z_total"]
                  ].sort_values(["TFV", "ser", "donor"], ignore_index=True)

    def summary(d: pd.DataFrame) -> dict:
        rmse = float(np.sqrt(np.mean(d["error"] ** 2)))
        return {
            "n_cells": len(d), "bias_yr": d["error"].mean(), "mae_yr": d["error"].abs().mean(),
            "rmse_yr": rmse, "rmse_pct_of_mean": 100.0 * rmse / d["observed"].mean(),
            "corr_obs_pred": float(np.corrcoef(d["observed"], d["predicted"])[0, 1]),
            "coverage95_sampling_se": float((d["z_sampling"].abs() < Z95).mean()),
            "coverage95_with_fill_sd": float((d["z_total"].abs() < Z95).mean()),
            "median_fill_sd_yr": float(d["fill_sd"].median()),
        }

    summ = pd.DataFrame([{"donor": k, **summary(cells.loc[cells["donor"] == k])} for k in ("GRECO", "national")])
    return cells, summ.astype({"n_cells": int})


def run_sensitivity(cfg: dict[str, Any]) -> None:
    """Write the weighting and hold-out tables (step 03)."""
    weighting = weighting_sensitivity(cfg)
    weighting.to_csv(output_path(cfg, "sensitivity_weighting"), index=False)
    print(weighting.round(2).to_string(index=False))
    cells, summary = gap_fill_holdout(cfg)
    cells.to_csv(output_path(cfg, "fill_holdout_cells"), index=False)
    summary.to_csv(output_path(cfg, "fill_holdout"), index=False)
    print(summary.round(3).to_string(index=False))
