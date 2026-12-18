"""Merge EFDA + GAMI stats, shift GAMI ages by Δ_G, select one TFV × GRECO series."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lib.config import excluded_tfv_set
from lib.paths import stats_path
from lib.raster_stats.common import is_excluded_tfv, normalize_tfv_label


def load_merged_stats(cfg: dict[str, Any]) -> pd.DataFrame:
    """
    Load EFDA + GAMI growth stats and return a single age–biomass table.

    EFDA (stand-replacing events): age = reference_year − year, keep age >= min_age_efda (2).
    No baseline subtraction: the curves go through zero.
    GAMI: age from the GAMI age column, keep age > min_age_gami.
    Excludes TFV 0 / 400 / forest / 504 / 506 (and any other labels in config.excluded_tfv).
    """
    efda_path = stats_path(cfg, "efda")
    gami_path = stats_path(cfg, "gami")
    ref_year = int(cfg.get("reference_year", 2020))
    min_e = float(cfg.get("min_age_efda", 2))
    min_g = float(cfg.get("min_age_gami", 35))
    excluded = excluded_tfv_set(cfg)

    efda = pd.read_parquet(efda_path)
    efda["TFV"] = efda["TFV"].map(normalize_tfv_label)
    efda["age"] = ref_year - efda["year"]
    efda = efda.drop(columns=["year"], errors="ignore")
    efda = efda.drop(columns=["ser"], errors="ignore")
    efda = efda.drop_duplicates().reset_index(drop=True)

    efda = efda.loc[efda["age"] >= min_e].reset_index(drop=True)

    gami = pd.read_parquet(gami_path)
    gami["TFV"] = gami["TFV"].map(normalize_tfv_label)
    if "age" not in gami.columns:
        if "year" in gami.columns:
            gami = gami.rename(columns={"year": "age"})
        else:
            raise KeyError(
                f"GAMI stats missing age column (looked for age / year): {gami_path}"
            )
    gami = gami.drop(columns=[c for c in ("year",) if c in gami.columns and c != "age"])
    gami = gami.drop(columns=["ser"], errors="ignore")
    gami = gami.loc[gami["age"] > min_g]
    gami = gami.drop_duplicates().reset_index(drop=True)

    efda["source"] = "efda"
    gami["source"] = "gami"
    combined = pd.concat([efda, gami], axis=0, ignore_index=True)
    mask = ~combined["TFV"].map(lambda t: is_excluded_tfv(t, excluded))
    combined = combined.loc[mask].reset_index(drop=True)
    return combined


def apply_age_shifts(
    df: pd.DataFrame, shifts: pd.DataFrame | None, delta_g_column: str = "delta_G"
) -> pd.DataFrame:
    """
    Shift GAMI ages by Δ_G (aligns GAMI on stand-replacing EFDA; data only):

        GAMI age ← age + Δ_G (+ Δ_E, kept at 0)

    ``shifts`` has columns TFV, delta_G (and optionally greco, delta_E). Missing entries get 0.
    GAMI rows are selected on their original age (> min_age_gami) before the shift. ``age_raw``
    keeps the unshifted age (the tail trim uses it, so every Δ_G fits the same data points).

    ``delta_g_column``: column of ``shifts`` used as Δ_G (``delta_G``, ``delta_G_q25``,
    ``delta_G_q75``); ``none`` applies no Δ_G.
    """
    out = df.copy()
    out["age_shifted"] = True
    out["age_raw"] = out["age"].astype(float)
    if shifts is None or shifts.empty:
        return out
    s = shifts.copy()
    s["TFV"] = s["TFV"].map(normalize_tfv_label)
    keys = ["TFV", "greco"] if "greco" in s.columns else ["TFV"]
    if delta_g_column == "none":
        s["delta_G"] = 0.0
    elif delta_g_column != "delta_G":
        s["delta_G"] = s[delta_g_column]
    for col in ("delta_G", "delta_E"):
        if col not in s.columns:
            s[col] = 0.0
    s = s[keys + ["delta_G", "delta_E"]].rename(columns={"greco": "grid"})
    left = ["TFV", "grid"] if "greco" in keys else ["TFV"]
    out["TFV"] = out["TFV"].map(normalize_tfv_label)
    out = out.merge(s, on=left, how="left")
    d_e = out["delta_E"].fillna(0.0).to_numpy(float)
    d_g = out["delta_G"].fillna(0.0).to_numpy(float)
    is_gami = out["source"].eq("gami").to_numpy()
    out["age"] = out["age"].astype(float) + d_e + np.where(is_gami, d_g, 0.0)
    return out.drop(columns=["delta_G", "delta_E"])


def filter_tfv_greco(
    df: pd.DataFrame,
    target: str,
    tfv: str,
    greco: Any,
    *,
    min_count: int = 10,
) -> pd.DataFrame:
    """Select one TFV × GRECO series for fitting; empty if too sparse."""
    sub = df.loc[(df["TFV"].astype(str) == str(tfv)) & (df["grid"] == greco)].copy()
    target_cols = [c for c in sub.columns if c.startswith(target)]
    if not target_cols:
        return pd.DataFrame()
    sub = sub.dropna(subset=target_cols).sort_values("age")
    count_col = f"{target}_count"
    if count_col not in sub.columns:
        return pd.DataFrame()
    sub = sub.loc[sub[count_col] >= min_count]
    if sub.empty:
        return pd.DataFrame()

    total_age_points = int(sub["age"].nunique())
    efda_mask = sub["source"].eq("efda")
    efda_age_points = int(sub.loc[efda_mask, "age"].nunique())
    if total_age_points <= 4 or efda_age_points <= 2:
        return pd.DataFrame()

    keep = ["age", *target_cols] + [c for c in ("source", "age_raw") if c in sub.columns]
    out = sub[keep].copy().reset_index(drop=True)
    out["TFV"] = str(tfv)
    out["greco"] = greco
    out["total_data_points"] = int(sub[count_col].sum())
    out["total_age_points"] = total_age_points
    out["EFDA_data_points"] = int(sub.loc[efda_mask, count_col].sum())
    out["EFDA_age_points"] = efda_age_points
    return out
