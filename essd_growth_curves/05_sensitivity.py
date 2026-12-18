#!/usr/bin/env python3
"""Sensitivity of the growth curves, scored against the NFI age-class means (validation only).

Runs (lib/sensitivity/sweep.py): central (04 output), Δ_G quartiles q25 / q75 and Δ_G = 0, CR
with c fixed at ``simple.c_sensitivity`` (3, Robinson et al. 2025), and every sweep of
``sensitivity.settings``. Each run refits all curves with one change. A ΔNBR run
(``efda_min_abs_dnbr``) first builds its own EFDA stats and Δ_G table under ``dnbr/`` (once). Outputs under
``<output_dir>/<sensitivity.out_dir>/``:

  <sweep>/net_accumulation_curves_agb_<run>.csv   refitted curves
  sensitivity_summary.csv               per run: fitted strata, CR / CR + linear counts,
                                        national R30 / AGB80 / t75 (RS and NFI), Δ% vs central,
                                        median per-stratum Δ%, RMSE / bias vs NFI
  sensitivity_pairs.csv                 per run × unit (species, GRECO) × metric: RS and NFI
  delta_g_band.csv                      per stratum: central metrics and Δ_G band

Examples::

  python3 05_sensitivity.py                      # fit missing runs, score all
  python3 05_sensitivity.py --only delta_g c_fixed
  python3 05_sensitivity.py --force              # refit every run
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

from lib.config import load_config  # noqa: E402
from lib.fit.curves import METRICS  # noqa: E402
from lib.paths import curves_path  # noqa: E402
from lib.sensitivity import nfi_paths, sensitivity_dir  # noqa: E402
from lib.sensitivity.nfi import load_area_weights, load_nfi_greco, load_nfi_species  # noqa: E402
from lib.sensitivity.sweep import build_runs, delta_g_band, run_all  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--only", nargs="+", default=None, metavar="SWEEP", help="sweeps to run (central always)")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--force", action="store_true", help="refit runs whose curves already exist")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.workers is not None:
        cfg["workers"] = args.workers
    root = sensitivity_dir(cfg)
    runs = build_runs(cfg)
    if args.only:
        known = {r["sweep"] for r in runs}
        unknown = sorted(set(args.only) - known)
        if unknown:
            p.error(f"unknown sweep(s) {unknown}; known: {sorted(known)}")
        runs = [r for r in runs if r["sweep"] == "central" or r["sweep"] in args.only]

    paths = nfi_paths(cfg)
    nfi_g, nfi_s = load_nfi_greco(paths["nfi_greco_csv"]), load_nfi_species(paths["nfi_species_csv"])
    area = load_area_weights(paths["area_parquet"])
    print(f"NFI: {len(nfi_g)} GRECO rows, {len(nfi_s)} species rows; {len(runs)} runs → {root}")

    summary, pairs = run_all(cfg, runs, root, nfi_g, nfi_s, area, force=args.force)
    root.mkdir(parents=True, exist_ok=True)
    summary.to_csv(root / "sensitivity_summary.csv", index=False)
    pairs.to_csv(root / "sensitivity_pairs.csv", index=False)
    cols = ["sweep", "run", "n_fitted", "n_crl"] + [f"national_{m}_dpct" for m in METRICS] + \
           [f"stratum_{m}_dpct_median" for m in METRICS] + ["species_agb_rmse", "greco_agb_rmse"]
    print(summary[[c for c in cols if c in summary.columns]].round(2).to_string(index=False))

    if (root / "delta_g" / "net_accumulation_curves_agb_dGq25.csv").is_file() and \
            (root / "delta_g" / "net_accumulation_curves_agb_dGq75.csv").is_file():
        band = delta_g_band(root, curves_path(cfg, "agb"))
        band.to_csv(root / "delta_g_band.csv", index=False)
        print("median relative Δ_G band width:",
              {m: round(float(band[f"{m}_50_band_rel"].median()), 3) for m in METRICS})
    print(f"Wrote {root / 'sensitivity_summary.csv'}; figure: python3 08_figures.py --only sensitivity")


if __name__ == "__main__":
    main()
