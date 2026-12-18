"""Stratified NFI harvest-age tables (step 00).

A tree's harvest age is its cored age at 1.30 m (AGE13, first visit) + the species age to
reach 1.30 m (``corr_age``) + ``age_offset`` (2.5 yr: harvests fall on average half-way
through the 5-year interval before the second visit). Only trees harvested between the two
visits are used.

Each table gives, per stratum: trees, plots, mean, median, SD, IQR, a plot-clustered SE of
the mean, the final- vs partial-cut split and the per-stem (W-weighted) mean used as a
sensitivity. Only the plot id, SER and campaign are read from PLACETTE (no coordinates).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.config import output_path
from lib.nfi.species import (
    expand_trees_to_tfv,
    load_espar_corr_age,
    load_espar_to_tfv,
    parse_ess_from_espar,
)
from lib.strata import ser_code_to_num

_PLACETTE_COLS = ["CAMPAGNE", "IDP", "SER"]
_ARBRE_COLS = ["CAMPAGNE", "IDP", "A", "ESPAR", "CIBLE", "AGE13", "W", "VEGET", "VEGET5"]


# ---------------------------------------------------------------- statistics

def clustered_se(age: np.ndarray, plot: np.ndarray) -> float:
    """SE of the mean age with trees clustered by plot (sandwich / CR1 estimator).

    Var = G/(G−1) · Σ_g (Σ_{i∈g} (x_i − x̄))² / n², G = number of plots. With one tree
    per plot it is the usual s/√n.
    """
    age = np.asarray(age, dtype=float)
    n = age.size
    sums = pd.Series(age - age.mean()).groupby(np.asarray(plot)).sum().to_numpy()
    g = sums.size
    if n < 2 or g < 2:
        return np.nan
    return float(np.sqrt(g / (g - 1.0) * np.sum(sums**2)) / n)


def weighted_mean(age: np.ndarray, w: np.ndarray) -> float:
    """Mean weighted by the NFI tree weight W (stems ha⁻¹ a tree stands for); trees
    without a positive W are left out."""
    age = np.asarray(age, dtype=float)
    w = np.asarray(w, dtype=float)
    ok = np.isfinite(age) & np.isfinite(w) & (w > 0)
    return float(np.average(age[ok], weights=w[ok])) if ok.any() else np.nan


def _summarise(g: pd.DataFrame) -> pd.Series:
    age = g["age"].to_numpy(dtype=float)
    final = g["final_cut"].to_numpy(dtype=bool)
    w = pd.to_numeric(g["W"], errors="coerce").to_numpy(dtype=float)
    q25, q75 = np.quantile(age, [0.25, 0.75])
    return pd.Series({
        "count": age.size,
        "mean": age.mean(),
        "median": float(np.median(age)),
        "std": float(np.std(age, ddof=1)) if age.size > 1 else np.nan,
        "iqr": float(q75 - q25),
        "n_plots": g["IDP"].nunique(),
        "se_clustered": clustered_se(age, g["IDP"].to_numpy()),
        "share_final_cut": float(final.mean()),
        "mean_final_cut": float(age[final].mean()) if final.any() else np.nan,
        "mean_partial_cut": float(age[~final].mean()) if (~final).any() else np.nan,
        "mean_w": weighted_mean(age, w),
        "n_eff_w": float(np.nansum(w) ** 2 / np.nansum(w**2)) if np.nansum(w) > 0 else np.nan,
    })


def _aggregate(df: pd.DataFrame, keys: list[str] | None) -> pd.DataFrame:
    cols = ["age", "IDP", "final_cut", "W"]
    if keys:
        out = df.groupby(keys, sort=True)[cols].apply(_summarise).reset_index()
    else:
        out = _summarise(df[cols]).to_frame().T
    return out.astype({"count": int, "n_plots": int})


# ---------------------------------------------------------------- NFI trees

def _veget_to_harvest_flag(code: object) -> float:
    """NFI VEGET / VEGET5 → living (0), harvested (1, codes 6 / 7) or unknown (NaN)."""
    if pd.isna(code) or str(code) == "N":
        return np.nan
    return 1.0 if str(code) in {"6", "7"} else 0.0


def mark_harvested_trees(df: pd.DataFrame) -> pd.DataFrame:
    """First-visit rows with ``coupe == 1`` when the tree was harvested before the second
    visit (matched on ``(IDP, A)``: living → harvested, or harvested at both)."""
    work = df.copy()
    work["etat1"] = work["VEGET"].map(_veget_to_harvest_flag)
    work["etat2"] = work["VEGET5"].map(_veget_to_harvest_flag)
    work["rank"] = work.groupby(["IDP", "A"])["CAMPAGNE"].rank(method="first")
    first = work.loc[work["rank"] == 1]
    second = work.loc[work["rank"] == 2]
    pairs = first[["IDP", "A", "etat1"]].merge(second[["IDP", "A", "etat2"]], on=["IDP", "A"])
    cut = pairs["etat1"].notna() & pairs["etat2"].eq(1)
    pairs["coupe"] = np.where(cut, 1.0, np.nan)
    return (first.drop(columns=["rank", "etat1", "etat2"])
            .merge(pairs[["IDP", "A", "coupe"]], on=["IDP", "A"], how="left"))


def plot_cut_share(marked: pd.DataFrame) -> pd.Series:
    """Share of each plot's first-visit trees harvested before the second visit."""
    return marked.assign(_cut=marked["coupe"].eq(1)).groupby("IDP")["_cut"].mean()


def _load_nfi_trees(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(harvested first-visit trees with species and SER, all marked first-visit trees).

    ``coupe`` is computed before dropping missing ESPAR: second-visit records of harvested
    trees often have only VEGET5 filled.
    """
    nfi = cfg["nfi"]
    sep = nfi.get("csv_sep", ";")
    placette = pd.read_csv(Path(nfi["placette"]).expanduser(), sep=sep, usecols=_PLACETTE_COLS)
    arbre = pd.read_csv(Path(nfi["arbre"]).expanduser(), sep=sep, usecols=_ARBRE_COLS,
                        dtype={"VEGET": str, "VEGET5": str, "ESPAR": str})
    marked = mark_harvested_trees(arbre.merge(placette, on=["IDP", "CAMPAGNE"], how="inner"))

    cut = marked.loc[marked["coupe"].eq(1)].copy()
    cut["plot_cut_share"] = cut["IDP"].map(plot_cut_share(marked))
    cut["ess"] = parse_ess_from_espar(cut["ESPAR"])
    cut = cut.dropna(subset=["ess"]).astype({"ess": int})
    cut["ser"] = cut["SER"].map(ser_code_to_num)
    cut["GRECO"] = cut["SER"].astype(str).str[0].str.upper()
    print(f"  harvested trees: {int(marked['coupe'].eq(1).sum()):,} ; with species: {len(cut):,}")
    return cut, marked


def _apply_ages(trees: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """Harvest age per cored tree, one row per TFV the tree belongs to (pure and mixture)."""
    species = cfg["species"]
    corr = load_espar_corr_age(species["espar_corr_age"])
    espar_map = load_espar_to_tfv(species["espar_to_tfv"], include_mixtures=bool(cfg["include_mixtures"]))

    age13 = pd.to_numeric(trees["AGE13"], errors="coerce")
    work = trees.loc[age13.notna() & (trees["CIBLE"] != 0) & (age13 < float(cfg["max_age13"]))].copy()
    work["AGE13"] = age13.loc[work.index]
    print(f"  harvested and cored (AGE13, CIBLE != 0): {len(work):,}")
    work = work.merge(corr, on="ess", how="left")
    work["age"] = work["AGE13"] + work["corr_age"] + float(cfg["age_offset"])
    work = work.dropna(subset=["age", "ser"]).astype({"ser": int})
    work["final_cut"] = work["plot_cut_share"] >= float(cfg["final_cut_share"])

    expanded = expand_trees_to_tfv(work, espar_map, ess_col="ess").rename(columns={"tfv": "ESSENCE"})
    return expanded.astype({"ESSENCE": int})


# ---------------------------------------------------------------- outputs

def harvest_age_diagnostics(marked: pd.DataFrame, aged: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    """National checks, one row per quantity (``name``, ``value``).

    * sample sizes, visit interval and offset;
    * harvested vs surviving cored trees on the same plots (difference of plot-mean AGE13):
      do the harvested trees differ from the other cored trees of their plot?
    * final-cut-like plots (≥ ``final_cut_share`` of first-visit trees cut) vs partial cuts
      (thinning, selection): share and mean age. The NFI cut indicator PRELEV5 exists only
      from 2010, so the share of the plot's trees cut is used instead.
    """
    first_visit = marked.groupby("IDP")["CAMPAGNE"].min()
    age13 = pd.to_numeric(marked["AGE13"], errors="coerce")
    cored = marked.assign(AGE13=age13).loc[
        age13.notna() & (marked["CIBLE"] != 0) & (age13 < float(cfg["max_age13"]))]
    diff = (cored.loc[cored["coupe"].eq(1)].groupby("IDP")["AGE13"].mean()
            - cored.loc[cored["coupe"].isna()].groupby("IDP")["AGE13"].mean()).dropna()
    final = aged["final_cut"].to_numpy(dtype=bool)
    rows = [
        ("first_visit_campaigns", f"{int(first_visit.min())}-{int(first_visit.max())}"),
        ("visit_interval_years", float(cfg["visit_interval_years"])),
        ("age_offset_years", float(cfg["age_offset"])),
        ("harvested_trees", int(marked["coupe"].eq(1).sum())),
        ("harvested_cored_trees_used", len(aged)),
        ("harvested_cored_plots", int(aged["IDP"].nunique())),
        ("cored_trees_per_plot_mean", float(aged.groupby("IDP").size().mean())),
        ("plots_with_harvested_and_surviving_cored", len(diff)),
        ("age13_harvested_minus_surviving_mean", float(diff.mean())),
        ("age13_harvested_minus_surviving_median", float(diff.median())),
        ("age13_harvested_minus_surviving_se", float(diff.std(ddof=1) / np.sqrt(len(diff)))),
        ("final_cut_share_threshold", float(cfg["final_cut_share"])),
        ("plot_cut_share_median", float(aged.drop_duplicates("IDP")["plot_cut_share"].median())),
        ("share_trees_final_cut", float(final.mean())),
        ("mean_age_all", float(aged["age"].mean())),
        ("mean_age_final_cut", float(aged.loc[final, "age"].mean())),
        ("mean_age_partial_cut", float(aged.loc[~final, "age"].mean())),
    ]
    return pd.DataFrame(rows, columns=["name", "value"])


def build_harvest_ages(cfg: dict[str, Any]) -> dict[str, Path]:
    """Write the harvest-age tables by TFV × (national, GRECO, SER) and forest-wide."""
    Path(cfg["output_dir"]).expanduser().mkdir(parents=True, exist_ok=True)
    trees, marked = _load_nfi_trees(cfg)
    aged = _apply_ages(trees, cfg)
    # Forest-wide tables count each tree once (the mixture expansion lists it under two TFVs).
    once = aged.drop_duplicates(subset=["IDP", "A"])
    tables = {
        "ages_tfv": _aggregate(aged, ["ESSENCE"]),
        "ages_greco_tfv": _aggregate(aged, ["ESSENCE", "GRECO"]),
        "ages_ser_tfv": _aggregate(aged, ["ESSENCE", "ser"]),
        "ages_ser_forest": _aggregate(once, ["ser"]),
        "ages_greco": _aggregate(once, ["GRECO"]),
        "ages_national": _aggregate(once, None),
        "harvest_age_diagnostics": harvest_age_diagnostics(marked, once, cfg),
    }
    written = {}
    for key, df in tables.items():
        written[key] = output_path(cfg, key)
        df.to_csv(written[key], index=False)
        print(f"  {written[key].name}: {len(df)} rows")
    return written
