"""Sensitivity runs: one change to the central config per run, refit, score against the NFI.

Runs (``build_runs``), grouped in sweeps:

* ``central``   the curves of 04_fit_curves.py (not refitted);
* ``delta_g``   GAMI ages shifted by the 25 % / 75 % quartiles of the TFV Δ_G, and by 0;
* ``c_fixed``   CR with c fixed at ``simple.c_sensitivity`` (3: Robinson et al. 2025, m = 0.67);
* every sweep of ``sensitivity.settings``: ``{sweep: {key: [values]}}``, one run per value
  (``none`` = switched off; dotted keys reach blocks, e.g. ``simple.best_daic``).

Row order: ``sensitivity.order`` (list of sweep names), see ``order_runs``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pandas as pd

from lib.fit.curves import METRICS
from lib.fit.pipeline import fit_target, load_fit_input
from lib.paths import curves_path, stats_path
from lib.sensitivity import sensitivity_cfg, sensitivity_dir
from lib.sensitivity.metrics import score, stratum_change, unit_pairs

DELTA_G_RUNS = {"dGq25": "delta_G_q25", "dGq75": "delta_G_q75", "dG0": "none"}
# Settings applied when the EFDA raster statistics are built (01): a run changing one gets its own
# EFDA stats parquet and its own Δ_G table (03), both built on first use under <sweep>/.
EFDA_BUILD_KEYS = ("efda_min_abs_dnbr", "efda_prior_events")


def parse_value(v):
    """Config value → float / str, or None for ``none`` / ``null`` (setting switched off)."""
    if v is None or (isinstance(v, str) and v.strip().lower() in ("none", "null")):
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def tag(v) -> str:
    return "none" if v is None else (f"{v:g}" if isinstance(v, float) else str(v))


def set_key(cfg: dict[str, Any], key: str, value) -> None:
    *path, last = key.split(".")
    d = cfg
    for p in path:
        d = d.setdefault(p, {})
    d[last] = value


def build_runs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    sens = sensitivity_cfg(cfg)
    runs = [{"sweep": "central", "name": "central", "changes": {}}]
    for name, col in DELTA_G_RUNS.items():
        runs.append({"sweep": "delta_g", "name": name, "changes": {"simple.delta_g_column": col}})
    c_sens = (cfg.get("simple") or {}).get("c_sensitivity")
    if c_sens is not None:
        runs.append({"sweep": "c_fixed", "name": f"cr_c{float(c_sens):g}",
                     "changes": {"simple.curve_form": "cr", "simple.c_fixed": float(c_sens)}})
    for sweep, settings in (sens.get("settings") or {}).items():
        for key, vals in settings.items():
            for v in (parse_value(x) for x in vals):
                name = f"{key.split('.')[-1]}_{tag(v)}"
                changes = {key: v}
                if key in EFDA_BUILD_KEYS:
                    d = sensitivity_dir(cfg) / sweep
                    changes["stats.efda"] = str(d / f"growth_stats_efda_{sweep}_{tag(v)}.parquet")
                    changes["simple.age_shifts"] = str(d / f"age_shifts_agb_{sweep}_{tag(v)}.csv")
                runs.append({"sweep": sweep, "name": name, "changes": changes})
    return order_runs(runs, sens.get("order"))


def order_runs(runs: list[dict[str, Any]], order: list[str] | None) -> list[dict[str, Any]]:
    """Central first, then the sweeps in ``order`` (sensitivity.order), then the unlisted ones in
    build order; runs keep their order within a sweep (stable sort). Sets the row order of the
    summary, pairs and the SI figure."""
    rank = {s: i for i, s in enumerate(order or [])}
    return sorted(runs, key=lambda r: -1 if r["sweep"] == "central" else rank.get(r["sweep"], len(rank)))


def prepare_inputs(cfg: dict[str, Any]) -> None:
    """Build a run's own EFDA stats (01, ``stats_workers``) and Δ_G table (03) when the run
    points to files that do not exist yet."""
    from lib.fit.pipeline import age_shifts_path, write_delta_g_table
    from lib.raster_stats.efda import build_efda_stats

    if not stats_path(cfg, "efda").is_file():
        if cfg.get("efda_prior_events") is not None:
            import importlib.util

            from lib.paths import raster_path

            if not raster_path(cfg, "prior_events").is_file():
                root = Path(__file__).resolve().parents[2]
                spec = importlib.util.spec_from_file_location("prior_events", root / "00c_build_prior_events.py")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                mod.build(cfg)
        print(f"  building EFDA stats → {stats_path(cfg, 'efda')} (dNBR ≥ {cfg.get('efda_min_abs_dnbr')}, "
              f"prior events: {cfg.get('efda_prior_events')})", flush=True)
        build_efda_stats(cfg)
    if not age_shifts_path(cfg).is_file():
        table, _, out = write_delta_g_table(cfg)
        print(f"  Δ_G table → {out}", flush=True)
        print(table.round(1).to_string(index=False), flush=True)


def run_all(
    base: dict[str, Any],
    runs: list[dict[str, Any]],
    out_root: Path,
    nfi_g: pd.DataFrame,
    nfi_s: pd.DataFrame,
    area: pd.DataFrame,
    *,
    force: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit (unless the curves CSV exists and not ``force``) and score every run.

    Returns (summary: one row per run, long: unit × metric pairs per run)."""
    central_csv = curves_path(base, "agb")
    if not central_csv.is_file():
        raise SystemExit(f"central curves not found ({central_csv}): run 04_fit_curves.py first")
    central = pd.read_csv(central_csv, dtype={"TFV": str, "greco": str})
    rows, longs = [], []
    for r in runs:
        if r["sweep"] == "central":
            path, curves = central_csv, central
        else:
            path = out_root / r["sweep"] / f"net_accumulation_curves_agb_{r['name']}.csv"
            if force or not path.is_file():
                cfg = copy.deepcopy(base)
                for k, v in r["changes"].items():
                    set_key(cfg, k, v)
                print(f"\n=== {r['sweep']} / {r['name']} {r['changes']}", flush=True)
                prepare_inputs(cfg)
                curves = fit_target(cfg, load_fit_input(cfg), "agb")
                path.parent.mkdir(parents=True, exist_ok=True)
                curves.to_csv(path, index=False)
            curves = pd.read_csv(path, dtype={"TFV": str, "greco": str})
        pairs = unit_pairs(curves, nfi_g, nfi_s, area)
        row = {"sweep": r["sweep"], "run": r["name"],
               "changes": "; ".join(f"{k}={tag(v)}" for k, v in r["changes"].items()), "curve_csv": str(path),
               **score(curves, pairs), **stratum_change(curves, central)}
        rows.append(row)
        longs.append(pairs.assign(sweep=r["sweep"], run=r["name"]))
        print(f"  {r['sweep']}/{r['name']}: fitted {row['n_fitted']}, R30 {row['national_R30_rs']:.2f}, "
              f"AGB80 {row['national_AGB80_rs']:.1f}, t75 {row['national_t75_rs']:.1f}, "
              f"species AGB RMSE {row['species_agb_rmse']:.1f}", flush=True)
    summary = pd.DataFrame(rows)
    ref = summary.loc[summary["sweep"] == "central"].iloc[0]
    for m in METRICS:
        summary[f"national_{m}_dpct"] = 100.0 * (summary[f"national_{m}_rs"] - ref[f"national_{m}_rs"]) / ref[
            f"national_{m}_rs"]
    return summary, pd.concat(longs, ignore_index=True)


def delta_g_band(out_root: Path, central_csv: Path) -> pd.DataFrame:
    """Per stratum: central metrics and the Δ_G band (min / max of the q25 and q75 runs)."""
    key = ["TFV", "greco"]
    cols = [f"{m}_50" for m in METRICS]

    def load(p: Path) -> pd.DataFrame:
        d = pd.read_csv(p, dtype={"TFV": str, "greco": str})
        return d.loc[d["gap_filled"] == 0, key + cols].set_index(key)

    c = load(central_csv)
    q = {n: load(out_root / "delta_g" / f"net_accumulation_curves_agb_{n}.csv") for n in ("dGq25", "dGq75")}
    both = q["dGq25"].join(q["dGq75"], lsuffix="_q25", rsuffix="_q75", how="inner")
    out = c.join(both, how="inner")
    for col in cols:
        lo = out[[f"{col}_q25", f"{col}_q75"]].min(axis=1)
        hi = out[[f"{col}_q25", f"{col}_q75"]].max(axis=1)
        out[f"{col}_band_rel"] = (hi - lo) / out[col]
    return out.reset_index()
