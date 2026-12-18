#!/usr/bin/env python3
"""Bootstrap uncertainty of the growth curves (see lib/fit/bootstrap.py).

Resamples the age points of every fitted TFV × GRECO (B draws), refits with the stratum's
central form, and writes next to the curves CSV (``<stem>`` = ``curves.agb`` without .csv)

  <stem>_bootstrap.csv          every draw (long)
  <stem>_uncertainty.csv        per-stratum SE / CI / spread / total of R30, AGB80, t75

With ``--merge`` the uncertainty columns are also added to the curves CSV (a backup
``*.pre_bootstrap.csv`` is written first; existing columns are replaced). 07_variance.py
needs them.

``--delta-g`` runs the same draws with each TFV's Δ_G redrawn too (stratum bootstrap of the TFV
median) and writes instead

  <age-shifts stem>_draws.csv      the Δ_G draws (TFV, draw, delta_G), for joint use downstream
  <stem>_bootstrap_dG.csv          every draw (long, with dG_offset)
  <stem>_uncertainty_dG.csv        *_dG columns (R30_se_fit_dG, …)

``--merge`` then adds only the *_dG columns; the fit-only columns are left as they are.

Example::

  python3 06_bootstrap.py --n-boot 200 --merge
  python3 06_bootstrap.py --n-boot 200 --merge --delta-g
  python3 06_bootstrap.py --max-strata 5 --n-boot 20     # smoke test
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import load_config  # noqa: E402
from lib.fit.age_shifts import delta_g_draws  # noqa: E402
from lib.fit.bootstrap import run_bootstrap, summarise, summarise_dg  # noqa: E402
from lib.fit.pipeline import age_shifts_path, load_age_shifts, load_fit_input  # noqa: E402
from lib.paths import curves_path, output_dir  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--n-boot", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--max-strata", type=int, default=None, help="Smoke test: first N strata only")
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--merge", action="store_true", help="Add the columns to the curves CSV")
    p.add_argument("--delta-g", action="store_true", help="Also redraw Δ_G in every draw (*_dG columns)")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.workers is not None:
        cfg["workers"] = args.workers
    out_dir = args.out_dir or output_dir(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    curves_csv = curves_path(cfg, "agb")
    curves = pd.read_csv(curves_csv)
    strata = curves.loc[curves["gap_filled"] == 0].to_dict("records")
    if args.max_strata:
        strata = strata[: args.max_strata]

    df = load_fit_input(cfg)
    dg, tag = None, ""
    if args.delta_g:
        shifts_csv = age_shifts_path(cfg)
        strata_diag = pd.read_csv(shifts_csv.with_name(shifts_csv.stem + "_strata.csv"), dtype={"TFV": str})
        tfvs = load_age_shifts(cfg)["TFV"]
        dg = delta_g_draws(cfg, strata_diag.rename(columns={"delta_G_stratum": "delta_G"}), args.n_boot, tfvs)
        dg_csv = out_dir / f"{shifts_csv.stem}_draws.csv"
        dg.to_csv(dg_csv, index=False)
        print(f"Δ_G draws → {dg_csv} ({dg['TFV'].nunique()} TFVs × {args.n_boot})")
        tag = "_dG"
    draws = run_bootstrap(cfg, df, strata, n_boot=args.n_boot, seed=args.seed, dg_draws=dg)
    draws_csv = out_dir / f"{curves_csv.stem}_bootstrap{tag}.csv"
    draws.to_csv(draws_csv, index=False)
    print(f"Draws → {draws_csv} ({len(draws)} rows, {draws['ok'].mean():.1%} converged)")

    if args.delta_g:
        unc = summarise_dg(draws, curves, seed=args.seed + 1)
        n_col = "boot_n_dG"
    else:
        unc = summarise(draws, curves, seed=args.seed + 1)
        n_col = "boot_n"
    if args.max_strata:
        unc = unc.dropna(subset=[n_col])
    unc_csv = out_dir / f"{curves_csv.stem}_uncertainty{tag}.csv"
    unc.to_csv(unc_csv, index=False)
    print(f"Uncertainty → {unc_csv} ({len(unc)} rows, {unc[n_col].notna().sum()} with bootstrap)")

    if args.merge:
        if args.max_strata:
            raise SystemExit("--merge refused with --max-strata")
        backup = curves_csv.with_suffix(".pre_bootstrap.csv")
        if not backup.exists():
            shutil.copy2(curves_csv, backup)
        new_cols = [c for c in unc.columns if c not in ("TFV", "greco")]
        base = curves.drop(columns=[c for c in new_cols if c in curves.columns])
        key = base[["TFV", "greco"]].astype(str)
        merged = pd.concat([base, key.merge(unc.astype({"TFV": str, "greco": str}), on=["TFV", "greco"],
                                            how="left")[new_cols]], axis=1)
        assert len(merged) == len(curves)
        merged.to_csv(curves_csv, index=False)
        print(f"Merged {len(new_cols)} columns into {curves_csv} (backup {backup.name})")


if __name__ == "__main__":
    main()
