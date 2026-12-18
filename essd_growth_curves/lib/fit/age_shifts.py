"""Δ_G: align GAMI ages on stand-replacing EFDA ages (data only; NFI is never used).

Per TFV × GRECO, the raw EFDA AGB distribution (all percentiles) at EFDA ages ``efda_ages``
is compared with the GAMI distribution over the same-width window of GAMI ages moved by a
shift s; stratum Δ_G = argmin_s Σ_p (G_p − E_p)².

One Δ_G per TFV (``delta_g_species_table``): median of its reliable strata, or the median of
its broadleaf / conifer group (too few reliable strata, a TFV median within
``delta_g_edge_margin`` of the search edge, or a TFV listed in ``delta_g_group_tfv``).
Quartiles give the Δ_G band (between-GRECO spread). A bootstrap over the same strata
(resampled with replacement, median recomputed) gives the sampling uncertainty of the TFV value
itself: ``delta_G_se_boot`` and ``delta_G_ci95_lo`` / ``_hi``. It covers which GRECOs happen to
inform the value, not the pixel-level error of each stratum's shift (≥ delta_g_min_pixels px).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from lib.paths import stats_path
from lib.raster_stats.common import normalize_tfv_label

# ``simple:`` block of the config: one Δ_G per TFV, group fallback.
DEFAULT_SIMPLE_SHIFTS: dict[str, Any] = {
    "delta_g_efda_ages": [30, 35],
    "delta_g_range": [-40, 25],
    "delta_g_min_pixels": 300,   # stand-replacing EFDA px at ages 30-35
    "delta_g_min_rise": 0.10,    # real minimum: cost rises >= 10 % on both sides of the best shift
    "delta_g_min_strata": 3,     # reliable strata needed for a TFV value, else broadleaf/conifer group
    "delta_g_edge_margin": 5,    # TFV median must lie > this far (yr) inside the search range, else group
    "delta_g_group_tfv": [],     # TFVs that always take the group value (flat GAMI curve: no identifiable shift)
    "delta_g_n_boot": 2000,      # bootstrap draws of the TFV median (strata resampled with replacement)
    "delta_g_seed": 0,
}


def _boot_medians(v: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Medians of ``n_boot`` resamples of ``v`` with replacement (constant if fewer than 2 values)."""
    v = np.sort(np.asarray(v, dtype=float))  # sorted: draws do not depend on the strata row order
    if len(v) < 2:
        return np.full(n_boot, float(v[0]) if len(v) else 0.0)
    return np.median(v[rng.integers(0, len(v), size=(n_boot, len(v)))], axis=1)


def _boot_median(v: np.ndarray, n_boot: int, rng: np.random.Generator) -> tuple[float, float, float]:
    """(SE, 2.5 %, 97.5 %) of the median of ``v`` over ``n_boot`` resamples with replacement."""
    med = _boot_medians(v, n_boot, rng)
    lo, hi = np.percentile(med, [2.5, 97.5])
    return (float(med.std(ddof=1)) if len(med) > 1 else 0.0), float(lo), float(hi)


# ---------------------------------------------------------------- Δ_G
def _side_rise(costs: np.ndarray, i: int) -> tuple[float, float]:
    """Relative rise of the matching cost above its minimum on each side of the best shift:
    max(cost left of i) / cost[i] − 1 and the same on the right (0 when i is at an end)."""
    best = max(float(costs[i]), 1e-12)
    left = float(costs[:i].max()) / best - 1.0 if i > 0 else 0.0
    right = float(costs[i + 1:].max()) / best - 1.0 if i < len(costs) - 1 else 0.0
    return left, right


def delta_g_strata(cfg: dict[str, Any]) -> pd.DataFrame:
    """Δ_G per TFV × GRECO from full-distribution matching (raw EFDA, raw GAMI ages)."""
    st = simple_shift_settings(cfg)
    ref = int(cfg.get("reference_year", 2020))
    e = pd.read_parquet(stats_path(cfg, "efda"))
    e["TFV"] = e["TFV"].map(normalize_tfv_label)
    e["age"] = ref - e["year"]
    g = pd.read_parquet(stats_path(cfg, "gami"))
    g["TFV"] = g["TFV"].map(normalize_tfv_label)
    if "age" not in g.columns:
        g = g.rename(columns={"year": "age"})
    e = e.drop(columns=["ser"], errors="ignore").drop_duplicates()
    g = g.drop(columns=["ser"], errors="ignore").drop_duplicates()
    e = e[e["biomasseM_count"] >= 10]
    g = g[g["biomasseM_count"] >= 10]
    pcols = [c for c in e.columns if c.startswith("biomasseM_") and c.endswith("th")]
    a0, a1 = st["delta_g_efda_ages"]
    shifts = np.arange(int(st["delta_g_range"][0]), int(st["delta_g_range"][1]) + 1)

    def vec(d: pd.DataFrame) -> np.ndarray:
        w = d["biomasseM_count"].to_numpy(float)
        return np.array([np.average(d[c].to_numpy(float), weights=w) for c in pcols])

    rows = []
    for (tfv, gr), ee in e.groupby(["TFV", "grid"]):
        E = ee[(ee["age"] >= a0) & (ee["age"] <= a1)]
        if E["age"].nunique() < 3:
            continue
        ev = vec(E)
        gg = g[(g["TFV"] == tfv) & (g["grid"] == gr)]
        tried, costs = [], []
        for s in shifts:
            G = gg[(gg["age"] >= max(5, a0 - s)) & (gg["age"] <= a1 - s)]
            if G["age"].nunique() < 3:
                continue
            tried.append(float(s))
            costs.append(float(np.sum((vec(G) - ev) ** 2)))
        if tried:
            costs_a = np.asarray(costs)
            i = int(np.argmin(costs_a))
            best_m, best_s = float(costs_a[i]), tried[i]
            rise_l, rise_r = _side_rise(costs_a, i)
            rows.append({"TFV": tfv, "greco": gr, "n_efda": int(E["biomasseM_count"].sum()), "delta_G": best_s,
                         "rmse": np.sqrt(best_m / len(pcols)), "at_edge": best_s in (shifts[0], shifts[-1]),
                         "rise_left": rise_l, "rise_right": rise_r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- one Δ_G per TFV
def simple_shift_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    return {**DEFAULT_SIMPLE_SHIFTS, **(cfg.get("simple") or {})}


def reliable_strata(strata: pd.DataFrame, cfg: dict[str, Any]) -> pd.Series:
    """Stratum Δ_G is reliable if it has >= delta_g_min_pixels EFDA pixels in the matching window
    and a real minimum: the cost rises >= delta_g_min_rise above the best on both sides (rejects
    best shifts at or near an edge, cost still falling, and flat cost curves)."""
    st = simple_shift_settings(cfg)
    rise = float(st["delta_g_min_rise"])
    return (
        (strata["n_efda"] >= int(st["delta_g_min_pixels"]))
        & (strata["rise_left"] >= rise)
        & (strata["rise_right"] >= rise)
    )


def delta_g_species_table(
    cfg: dict[str, Any], strata: pd.DataFrame, tfvs=None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One Δ_G per TFV (see ``_tfv_value_sets`` for the rule).

    ``delta_G_q25`` / ``delta_G_q75`` are the quartiles of the TFV's set of strata (between-GRECO
    band); ``delta_G_se_boot``, ``delta_G_ci95_lo`` / ``_hi`` bootstrap its median (source rule
    kept as in the central value). Δ_E = 0. Returns (per-TFV table, per-stratum diagnostics).
    """
    st = simple_shift_settings(cfg)
    sets, diag = _tfv_value_sets(cfg, strata, tfvs)
    n_boot, seed = int(st["delta_g_n_boot"]), int(st["delta_g_seed"])
    rows = []
    for tfv, v in sets.items():
        vals = pd.Series(v["values"], dtype=float)
        if len(vals):
            q25, med, q75 = float(vals.quantile(0.25)), float(vals.median()), float(vals.quantile(0.75))
            se, c_lo, c_hi = _boot_median(v["values"], n_boot, np.random.default_rng([seed, v["key"]]))
        else:
            q25 = med = q75 = se = c_lo = c_hi = 0.0
        rows.append({"TFV": tfv, "group": v["group"], "delta_G": med, "delta_G_q25": q25, "delta_G_q75": q75,
                     "delta_G_se_boot": se, "delta_G_ci95_lo": c_lo, "delta_G_ci95_hi": c_hi,
                     "delta_G_source": v["source"], "n_reliable": v["n_reliable"], "delta_E": 0.0})
    return pd.DataFrame(rows), diag


def delta_g_draws(cfg: dict[str, Any], strata: pd.DataFrame, n_draws: int, tfvs=None) -> pd.DataFrame:
    """Bootstrap draws of each TFV's Δ_G (columns TFV, draw, delta_G), same streams as the table's
    ``delta_G_se_boot``: TFVs on the same group value share their draws, and draw i of a TFV is
    meant to be used by all its GRECO strata in curve-bootstrap draw i."""
    st = simple_shift_settings(cfg)
    seed = int(st["delta_g_seed"])
    sets, _ = _tfv_value_sets(cfg, strata, tfvs)
    out = []
    for tfv, v in sets.items():
        d = _boot_medians(v["values"], n_draws, np.random.default_rng([seed, v["key"]]))
        out.append(pd.DataFrame({"TFV": tfv, "draw": np.arange(n_draws), "delta_G": d}))
    return pd.concat(out, ignore_index=True)


def _tfv_value_sets(
    cfg: dict[str, Any], strata: pd.DataFrame, tfvs=None
) -> tuple[dict[str, dict[str, Any]], pd.DataFrame]:
    """Set of stratum Δ_G values behind each TFV value.

    TFV value = median of its reliable strata when there are >= delta_g_min_strata of them and
    that median lies strictly more than delta_g_edge_margin inside the search range (a median near an edge
    means the strata may be truncated by the range); otherwise the median over all reliable
    strata of its group (broadleaf or conifer, from ``lib.constants.TFV_GROUP``). TFVs in
    ``delta_g_group_tfv`` (island forests: GAMI AGB flat with age, so the match has no clear
    optimum) always take the group value, and their strata stay out of the group median.

    ``tfvs``: all TFV labels to cover (default: those in ``strata``); a TFV with no stratum row
    gets its group value. Returns ({TFV: group, values, source, key (random stream), n_reliable},
    per-stratum diagnostics).
    """
    from lib.constants import tfv_broad_group

    st = simple_shift_settings(cfg)
    s = strata.copy()
    s["TFV"] = s["TFV"].map(normalize_tfv_label)
    s["reliable"] = reliable_strata(s, cfg)
    s["group"] = s["TFV"].map(tfv_broad_group)
    group_only = {normalize_tfv_label(t) for t in (st.get("delta_g_group_tfv") or [])}
    rel = s[s["reliable"]]

    group_v = {g: v.to_numpy(float) for g, v in rel[~rel["TFV"].isin(group_only)].groupby("group")["delta_G"]}
    labels = sorted({normalize_tfv_label(t) for t in (tfvs if tfvs is not None else s["TFV"])},
                    key=lambda t: float(t))
    lo, hi = (float(v) for v in st["delta_g_range"])
    margin = float(st.get("delta_g_edge_margin") or 0.0)
    sets: dict[str, dict[str, Any]] = {}
    for tfv in labels:
        r = rel.loc[rel["TFV"] == tfv, "delta_G"].to_numpy(float)
        grp = tfv_broad_group(tfv)
        own = len(r) >= int(st["delta_g_min_strata"]) and tfv not in group_only
        near_edge = own and not (lo + margin < float(np.median(r)) < hi - margin)  # strict
        if own and not near_edge:
            # one random stream per value set (TFV code, or group above any 10·TFV code)
            values, source, key = r, "species", int(round(10 * float(tfv)))
        elif grp in group_v:
            source = "group (edge)" if near_edge else "group (set)" if tfv in group_only else "group"
            values, key = group_v[grp], 100_000 + sorted(group_v).index(grp)
        else:
            values, source, key = np.array([]), "none (0)", 0
        sets[tfv] = {"group": grp, "values": values, "source": source, "key": key, "n_reliable": int(len(r))}
    diag = s[["TFV", "greco", "group", "n_efda", "delta_G", "rise_left", "rise_right", "reliable"]]
    return sets, diag.rename(columns={"delta_G": "delta_G_stratum"})
