"""Attach the NFI mean harvest age to the disturbance trend cells (step 01).

Each harvest TFV×SER cell takes the first available value of the cascade
TFV×SER (shrunk toward TFV×GRECO) → TFV×GRECO → national TFV; sparse TFVs first borrow a
denser donor species (``tfv_aliases``). Gap-filled cells get an extra SD for how far the
true local mean may sit from the donor (``harvest_age_fill_sd``). Natural cells get NaN.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.config import output_path, tfv_alias_pairs
from lib.constants import (
    DICT_GROUP_TFVS,
    GAP_FILLED_ALIAS_SER,
    GAP_FILLED_GRECO,
    GAP_FILLED_NATIONAL,
    GAP_FILLED_SER,
    SOURCE_LABELS,
)
from lib.harvest_age.se import add_harvest_age_columns
from lib.harvest_age.shrink import estimate_cv, shrink_ser_to_greco
from lib.strata import greco_of_ser, normalize_agent

VALUE_COLS = (
    "mean_harvest_age", "mean_harvest_age_err", "harvest_age_sd", "n_trees", "n_plots",
    "share_final_cut", "mean_final_cut", "mean_partial_cut",
    "mean_harvest_age_raw", "mean_harvest_age_err_raw", "harvest_age_shrink_weight",
)
_SHRINK_COLS = ["mean_harvest_age_raw", "mean_harvest_age_err_raw", "harvest_age_shrink_weight"]
_TABLE_COLS = [
    "TFV", "ser", "GRECO", "agent", "total_area",
    "mean_harvest_age", "mean_harvest_age_err", *_SHRINK_COLS,
    "harvest_age_fill_sd", "mean_harvest_age_err_total", "harvest_age_sd", "n_trees", "n_plots",
    "share_final_cut", "mean_final_cut", "mean_partial_cut",
    "harvest_age_gap_filled", "harvest_age_source",
]
_SOURCE_ORDER = ["direct", "large region", "national", "species alias",
                 "species alias + large region", "species alias + national"]


# ---------------------------------------------------------------- age tables

def load_age_tables(cfg: dict[str, Any]) -> dict[str, pd.DataFrame]:
    """The three TFV age tables written by 00 (``ser``, ``greco``, ``tfv``), numeric TFV."""
    tables = {}
    for name, key in (("ser", "ages_ser_tfv"), ("greco", "ages_greco_tfv"), ("tfv", "ages_tfv")):
        path = output_path(cfg, key)
        if not path.is_file():
            raise FileNotFoundError(f"Age table not found: {path}\nRun 00_build_harvest_ages.py first.")
        df = add_harvest_age_columns(pd.read_csv(path))
        df["TFV"] = pd.to_numeric(df["ESSENCE"], errors="coerce")
        tables[name] = df.dropna(subset=["TFV"]).astype({"TFV": int})
    return tables


def apply_tfv_aliases(df: pd.DataFrame, aliases: list[tuple[int, int]], keys: list[str]) -> pd.DataFrame:
    """Copy the source TFV's rows onto each target TFV (in order; a target can feed a later one)."""
    out = df.copy()
    for target, source in aliases:
        src = out.loc[out["TFV"] == source].assign(TFV=target, ESSENCE=target)
        if not src.empty:
            out = pd.concat([out, src], ignore_index=True).drop_duplicates(subset=keys, keep="last")
    return out


def _alias_free(df: pd.DataFrame, alias_targets: set[int]) -> pd.DataFrame:
    """Real NFI strata only (alias copies would duplicate their donor)."""
    return df.loc[~df["TFV"].isin(alias_targets)]


def _eligible(df: pd.DataFrame, min_count: int) -> pd.DataFrame:
    return df.loc[pd.to_numeric(df["count"], errors="coerce") > min_count].copy()


# ---------------------------------------------------------------- cascade

def _fill_level(base: pd.DataFrame, donor: pd.DataFrame, keys: list[str], level: int) -> pd.DataFrame:
    """Fill still-missing cells from ``donor`` on ``keys``; record the level.

    ``harvest_age_sd``, ``n_trees`` etc. then describe the donor's sample.
    """
    donor = donor.assign(**{c: np.nan for c in VALUE_COLS if c not in donor.columns})
    right = donor[keys + list(VALUE_COLS)].rename(columns={c: f"_{c}" for c in VALUE_COLS})
    out = base.merge(right, on=keys, how="left")
    miss = out["mean_harvest_age"].isna() & out["_mean_harvest_age"].notna()
    for c in VALUE_COLS:
        out.loc[miss, c] = out.loc[miss, f"_{c}"]
    out.loc[miss, "harvest_age_gap_filled"] = level
    return out.drop(columns=[f"_{c}" for c in VALUE_COLS])


def between_var(means: pd.Series, se: pd.Series) -> float:
    """Between-stratum variance of stratum means by moments: var(means) − mean(SE²), ≥ 0."""
    m = pd.to_numeric(means, errors="coerce")
    s = pd.to_numeric(se, errors="coerce")
    ok = m.notna() & s.notna()
    if ok.sum() < 2:
        return np.nan
    return float(max(m[ok].var(ddof=1) - np.mean(s[ok] ** 2), 0.0))


def _broad_class(tfv: int) -> str:
    return "deciduous" if "deciduous" in DICT_GROUP_TFVS.get(float(tfv), "").lower() else "conifer"


def fill_spread_sd(out: pd.DataFrame, ser_el: pd.DataFrame, greco_el: pd.DataFrame,
                   tfv_el: pd.DataFrame) -> np.ndarray:
    """SD added to a gap-filled cell's SE: how far its true mean may sit from the donor's.

    * GRECO fill: between-SER SD of the TFV within that GRECO (fallback: the TFV's median
      over GRECOs, then the median over all);
    * national fill: between-GRECO SD of the TFV (fallback: median over TFVs);
    * species alias, any level: between-TFV SD of the national means of its broad class
      (deciduous / conifer), added to the geographic term.
    Inputs are alias-free, unshrunk tables. Direct cells get 0.
    """
    v_g = {k: between_var(d["mean_harvest_age"], d["mean_harvest_age_err"])
           for k, d in ser_el.assign(GRECO=greco_of_ser(ser_el["ser"])).groupby(["TFV", "GRECO"])}
    v_g_tfv = pd.Series(v_g).groupby(level=0).median().to_dict() if v_g else {}
    v_g_all = float(np.nanmedian(list(v_g.values()))) if v_g else 0.0
    v_n = {t: between_var(d["mean_harvest_age"], d["mean_harvest_age_err"]) for t, d in greco_el.groupby("TFV")}
    v_n_all = float(np.nanmedian(list(v_n.values()))) if v_n else 0.0
    v_a = {c: between_var(d["mean_harvest_age"], d["mean_harvest_age_err"])
           for c, d in tfv_el.assign(cls=tfv_el["TFV"].map(_broad_class)).groupby("cls")}

    def first_finite(*vals: float | None) -> float:
        return next((v for v in vals if v is not None and np.isfinite(v)), 0.0)

    var = np.zeros(len(out))
    rows = zip(out["harvest_age_gap_filled"], out["TFV"], out["GRECO"], out["harvest_age_species_alias"])
    for i, (lvl, tfv, greco, alias) in enumerate(rows):
        if not np.isfinite(lvl):
            var[i] = np.nan
            continue
        if lvl == GAP_FILLED_GRECO:
            var[i] = first_finite(v_g.get((tfv, greco)), v_g_tfv.get(tfv), v_g_all)
        elif lvl == GAP_FILLED_NATIONAL:
            var[i] = first_finite(v_n.get(tfv), v_n_all)
        if alias:
            var[i] += first_finite(v_a.get(_broad_class(tfv)))
    return np.sqrt(var)


def _load_trend_cells(cfg: dict[str, Any]) -> pd.DataFrame:
    """Disturbance trend cells (TFV × SER × agent) with numeric keys and a GRECO letter."""
    out = pd.read_csv(Path(cfg["trends_csv"]).expanduser())
    out["TFV"] = pd.to_numeric(out["TFV"], errors="coerce")
    out = out.dropna(subset=["TFV"]).astype({"TFV": int})
    out["ser"] = pd.to_numeric(out["ser"], errors="coerce").astype(int)
    out["GRECO"] = greco_of_ser(out["ser"])
    out["agent"] = normalize_agent(out["agent"])
    # Keep the rate cascade's gap_filled; reset any harvest-age column of an earlier run.
    return out.drop(columns=[c for c in (*VALUE_COLS, "harvest_age_gap_filled") if c in out.columns])


def build_harvest_age_cells(cfg: dict[str, Any], ages: dict[str, pd.DataFrame] | None = None,
                            mean_col: str = "mean") -> pd.DataFrame:
    """Trend cells with the cascade-filled mean harvest age (in memory).

    ``mean_col`` picks the stratum mean of the age tables (``mean``; sensitivity ``mean_w``).
    """
    min_count = int(cfg["min_count"])
    aliases = tfv_alias_pairs(cfg)
    alias_targets = {t for t, _ in aliases}
    ages = load_age_tables(cfg) if ages is None else ages
    if mean_col != "mean":
        ages = {k: v.assign(mean_harvest_age=pd.to_numeric(v[mean_col], errors="coerce"))
                for k, v in ages.items()}
    ser = apply_tfv_aliases(ages["ser"], aliases, ["TFV", "ser"])
    greco = apply_tfv_aliases(ages["greco"], aliases, ["TFV", "GRECO"])
    tfv = apply_tfv_aliases(ages["tfv"], aliases, ["TFV"])
    ser_el, greco_el, tfv_el = (_eligible(t, min_count) for t in (ser, greco, tfv))
    ser_raw = ser_el

    if cfg["ser_shrinkage"]:
        cv = estimate_cv(_alias_free(ser, alias_targets), _alias_free(greco, alias_targets), min_count)
        ser_el = shrink_ser_to_greco(ser_el, greco_el, cv)
        if mean_col == "mean":
            print(f"  SER → GRECO shrinkage: cv = {cv:.3f}, median weight on the SER mean "
                  f"{ser_el['harvest_age_shrink_weight'].median():.2f}")
    else:
        ser_el = ser_el.assign(mean_harvest_age_raw=ser_el["mean_harvest_age"],
                               mean_harvest_age_err_raw=ser_el["mean_harvest_age_err"],
                               harvest_age_shrink_weight=1.0)

    cells = _load_trend_cells(cfg)
    empty = pd.DataFrame(np.nan, index=cells.index, columns=[*VALUE_COLS, "harvest_age_gap_filled"])
    out = pd.concat([cells, empty], axis=1)
    out = _fill_level(out, ser_el, ["TFV", "ser"], GAP_FILLED_SER)
    out = _fill_level(out, greco_el, ["TFV", "GRECO"], GAP_FILLED_GRECO)
    out = _fill_level(out, tfv_el, ["TFV"], GAP_FILLED_NATIONAL)
    out.loc[~out["harvest_age_gap_filled"].eq(GAP_FILLED_SER), _SHRINK_COLS] = np.nan

    out["harvest_age_species_alias"] = out["TFV"].isin(alias_targets)
    alias_ser = out["harvest_age_species_alias"] & out["harvest_age_gap_filled"].eq(GAP_FILLED_SER)
    out.loc[alias_ser, "harvest_age_gap_filled"] = GAP_FILLED_ALIAS_SER
    source = out["harvest_age_gap_filled"].map(SOURCE_LABELS)
    geo_alias = out["harvest_age_species_alias"] & out["harvest_age_gap_filled"].isin(
        [GAP_FILLED_GRECO, GAP_FILLED_NATIONAL])
    out["harvest_age_source"] = source.where(~geo_alias, "species alias + " + source)
    out["harvest_age_fill_sd"] = fill_spread_sd(
        out, _alias_free(ser_raw, alias_targets), _alias_free(greco_el, alias_targets),
        _alias_free(tfv_el, alias_targets))
    out["mean_harvest_age_err_total"] = np.hypot(out["mean_harvest_age_err"], out["harvest_age_fill_sd"])

    natural = out["agent"].eq("natural")
    extra = ["harvest_age_gap_filled", "harvest_age_source", "harvest_age_fill_sd", "mean_harvest_age_err_total"]
    out.loc[natural, list(VALUE_COLS) + extra] = np.nan
    out["harvest_age_species_alias"] = out["harvest_age_species_alias"].astype(object).where(~natural)
    return out.drop_duplicates()


# ---------------------------------------------------------------- outputs

def coverage_table(out: pd.DataFrame) -> pd.DataFrame:
    """Harvest cells, forest-area share, sample sizes and area-weighted SEs per source."""
    h = out.loc[out["mean_harvest_age"].notna()].copy()
    h["_area"] = pd.to_numeric(h["total_area"], errors="coerce").fillna(0.0)

    def row(label: str, g: pd.DataFrame) -> dict:
        a = g["_area"]
        wavg = (lambda c: float(np.average(g[c], weights=a))) if a.sum() > 0 else (lambda c: np.nan)
        return {"harvest_age_source": label, "n_cells": len(g),
                "forest_area_share_pct": 100.0 * a.sum() / h["_area"].sum(),
                "median_n_trees": float(g["n_trees"].median()), "median_n_plots": float(g["n_plots"].median()),
                "area_weighted_err_sampling": wavg("mean_harvest_age_err"),
                "area_weighted_err_total": wavg("mean_harvest_age_err_total")}

    rows = [row(s, h.loc[h["harvest_age_source"] == s]) for s in _SOURCE_ORDER
            if (h["harvest_age_source"] == s).any()]
    return pd.DataFrame(rows + [row("all", h)])


def attach_harvest_age(cfg: dict[str, Any]) -> dict[str, Path]:
    """Write the mean-harvest-age table, the trends with harvest age and the coverage table."""
    out = build_harvest_age_cells(cfg)
    paths = {k: output_path(cfg, k) for k in
             ("harvest_age_table", "trends_with_harvest_age", "harvest_age_coverage")}
    paths["harvest_age_table"].parent.mkdir(parents=True, exist_ok=True)
    out[[c for c in _TABLE_COLS if c in out.columns]].to_csv(paths["harvest_age_table"], index=False)
    out.to_csv(paths["trends_with_harvest_age"], index=False)
    cov = coverage_table(out)
    cov.to_csv(paths["harvest_age_coverage"], index=False)
    print(cov.round(2).to_string(index=False))
    for p in paths.values():
        print(f"  {p.name}")
    return paths
