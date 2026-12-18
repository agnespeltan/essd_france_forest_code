"""End-to-end fitting: input (EFDA + Δ_G-shifted GAMI) → per-stratum fit → drop / gap-fill → CSV."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.config import excluded_tfv_set
from lib.constants import TARGET_COLUMN_PREFIX
from lib.fit.fill_missing import add_gap_filled_rows, drop_poor_fits
from lib.fit.preprocess import apply_age_shifts, load_merged_stats
from lib.fit.simple import fit_simple_tfv, simple_settings
from lib.paths import curves_path, output_dir, resolve_under
from lib.raster_stats.common import is_excluded_tfv, normalize_tfv_label


def _shift_info(shifts: pd.DataFrame | None, column: str) -> dict[str, dict[str, Any]]:
    """Per TFV: the Δ_G applied and its source (written to every curve row)."""
    if shifts is None or "TFV" not in shifts.columns:
        return {}
    out = {}
    for r in shifts.to_dict("records"):
        tfv = normalize_tfv_label(r["TFV"])
        val = 0.0 if column == "none" else float(r.get(column, np.nan))
        out[tfv] = {"delta_G": val, "delta_G_source": r.get("delta_G_source", ""),
                    "delta_G_q25": r.get("delta_G_q25", np.nan), "delta_G_q75": r.get("delta_G_q75", np.nan)}
    return out


def _unique_tfv_greco_pairs(df: pd.DataFrame, excluded: set[str]) -> list[tuple[str, Any]]:
    pairs = df[["TFV", "grid"]].drop_duplicates()
    return [(normalize_tfv_label(t), g) for t, g in zip(pairs["TFV"], pairs["grid"])
            if not is_excluded_tfv(normalize_tfv_label(t), excluded)]


def tfv_grecos(cfg: dict[str, Any], df: pd.DataFrame) -> dict[str, list[Any]]:
    """GRECOs per TFV in the fit input (excluded TFVs removed)."""
    by_tfv: dict[str, list[Any]] = {}
    for tfv, greco in _unique_tfv_greco_pairs(df, excluded_tfv_set(cfg)):
        by_tfv.setdefault(tfv, []).append(greco)
    return by_tfv


def fit_rows(cfg: dict[str, Any], df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Fit every TFV (one task per TFV, so its fallback shape is fitted once); no drop / gap-fill."""
    by_tfv = tfv_grecos(cfg, df)
    info = _shift_info(load_age_shifts(cfg), str(simple_settings(cfg)["delta_g_column"]))
    workers = int(cfg.get("workers", 4))
    frames: list[pd.DataFrame] = []
    with ProcessPoolExecutor(max_workers=max(workers, 1)) as ex:
        futs = {ex.submit(fit_simple_tfv, df, target, t, g, cfg, info.get(t)): t for t, g in by_tfv.items()}
        for i, fu in enumerate(as_completed(futs), start=1):
            r = fu.result()
            if r is not None and not r.empty:
                frames.append(r)
            print(f"  {i}/{len(by_tfv)} TFVs", flush=True)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def age_shifts_path(cfg: dict[str, Any]) -> Path:
    """Per-TFV Δ_G table (``simple.age_shifts``, written by 03_delta_g.py) under output_dir."""
    name = (cfg.get("simple") or {}).get("age_shifts") or "age_shifts_agb_simple.csv"
    return resolve_under(output_dir(cfg), name)


def write_delta_g_table(cfg: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    """Per-TFV Δ_G table → ``age_shifts_path``; per-stratum diagnostics → ``<name>_strata.csv``."""
    from lib.fit.age_shifts import delta_g_species_table, delta_g_strata
    from lib.paths import stats_path

    out = age_shifts_path(cfg)
    strata = delta_g_strata(cfg)
    excluded = excluded_tfv_set(cfg)
    tfvs: set[str] = set()
    for which in ("efda", "gami"):
        tfvs |= set(pd.read_parquet(stats_path(cfg, which), columns=["TFV"])["TFV"].map(normalize_tfv_label))
    table, diag = delta_g_species_table(cfg, strata, [t for t in tfvs if not is_excluded_tfv(t, excluded)])
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    diag.to_csv(out.with_name(out.stem + "_strata.csv"), index=False)
    return table, diag, out


def load_age_shifts(cfg: dict[str, Any]) -> pd.DataFrame | None:
    """Δ_G table (see ``age_shifts_path``); None if missing (no shift applied)."""
    path = age_shifts_path(cfg)
    if not path.is_file():
        print(f"Age-shift table not found ({path}); no shifts applied")
        return None
    return pd.read_csv(path, dtype={"TFV": str})


def load_fit_input(cfg: dict[str, Any]) -> pd.DataFrame:
    """Merged EFDA + GAMI stats with GAMI ages shifted by Δ_G (column ``simple.delta_g_column``)."""
    df = load_merged_stats(cfg)
    return apply_age_shifts(df, load_age_shifts(cfg), str(simple_settings(cfg)["delta_g_column"]))


def fit_target(cfg: dict[str, Any], df: pd.DataFrame, target_key: str) -> pd.DataFrame:
    """Fit all TFV × GRECO strata for one target (e.g. agb → biomasseM), then drop / gap-fill."""
    if target_key not in TARGET_COLUMN_PREFIX:
        raise KeyError(f"Unknown fit target '{target_key}'. Known: {list(TARGET_COLUMN_PREFIX)}")
    target = TARGET_COLUMN_PREFIX[target_key]
    print(f"Fitting {target_key} ({target}) — {simple_settings(cfg)}")
    results = fit_rows(cfg, df, target)
    return _drop_and_fill(results, cfg, excluded_tfv_set(cfg)) if not results.empty else results


def _drop_and_fill(results: pd.DataFrame, cfg: dict[str, Any], excluded: set[str]) -> pd.DataFrame:
    """Rule 0: min(R2_25,R2_50,R2_75) > r2_min; Rules 1–4: gap-fill (see fill_missing)."""
    r2_min = float(cfg.get("r2_min", 0.2))
    results = drop_poor_fits(results, r2_min=r2_min)
    return add_gap_filled_rows(results, cfg=cfg, excluded_tfv=excluded)


def fit_growth_curves(cfg: dict[str, Any]) -> dict[str, Any]:
    """Fit the growth curves and write the configured CSV outputs."""
    df = load_fit_input(cfg)
    output_dir(cfg).mkdir(parents=True, exist_ok=True)
    written: dict[str, Any] = {}
    for target_key in cfg.get("fit_targets", ["agb"]):
        result = fit_target(cfg, df, target_key)
        out = curves_path(cfg, target_key)
        if result.empty:
            print(f"No fits for {target_key}; writing empty CSV to {out}")
            result = pd.DataFrame(columns=["TFV", "greco", "gap_filled", "form", "target"])
        result.to_csv(out, index=False)
        print(f"Wrote {len(result)} rows → {out}")
        written[target_key] = out
    return written
