#!/usr/bin/env python3
"""Figures, written to ``figure_dir`` (or --figure-dir):

  paper        Fig. 2, SI1, SI2 (growth curves, R30 / AGB80 / t75 vs NFI and Robinson)
  delta_g      Figure_SI_delta_G.png: Δ_G per forest type (tables of 03_delta_g.py)
  curve_form   Figure_SI_curve_form.png: where CR + linear beats CR (AIC), and R30 / AGB80 / t75
               of the CR-only vs CR + linear-only fits (05_sensitivity.py, sweep curve_form)
  support      Figure_SI_curve_support.png: curve_form, shape_source and age_max_supported per TFV × GRECO
               (gap-filled cells hatched; curves must not be extrapolated beyond age_max_supported)
  sensitivity  Figure_SI_sensitivity.png: per-stratum change (%) of R30, AGB80, t75 vs the
               central run (median, 25–75 %), per sensitivity run (05_sensitivity.py outputs);
               Figure_SI_sensitivity_nfi.png: each run vs the NFI age-class means per species
               and per GRECO (RS − NFI % for R30, AGB80, t75; AGB RMSE)

Examples::

  python3 08_figures.py
  python3 08_figures.py --only delta_g sensitivity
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

import pandas as pd  # noqa: E402

from lib.config import load_config  # noqa: E402
from lib.figures.fig_curve_form import run_curve_form_figure  # noqa: E402
from lib.figures.fig_curve_support import run_curve_support_figure  # noqa: E402
from lib.figures.fig_delta_g import run_delta_g_figure  # noqa: E402
from lib.figures.fig_growth import run_figures  # noqa: E402
from lib.sensitivity import sensitivity_dir  # noqa: E402
from lib.sensitivity.figures import fig_sensitivity, fig_sensitivity_nfi  # noqa: E402

FIGURES = ("paper", "delta_g", "curve_form", "support", "sensitivity")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--figure-dir", type=Path, default=None, help="PNG output dir (default: config figure_dir)")
    p.add_argument("--only", nargs="+", choices=FIGURES, default=list(FIGURES))
    args = p.parse_args()

    cfg = load_config(args.config)
    fig_dir = args.figure_dir or (Path(cfg["figure_dir"]).expanduser() if cfg.get("figure_dir") else None)
    if fig_dir is None:
        p.error("figure_dir missing (set in config or pass --figure-dir)")
    fig_dir.mkdir(parents=True, exist_ok=True)

    if "paper" in args.only:
        print(f"Paper figures → {run_figures(cfg, figure_dir=fig_dir)}")
    if "delta_g" in args.only:
        print(f"Δ_G figure → {run_delta_g_figure(cfg, fig_dir)}")
    if "curve_form" in args.only:
        print(f"Curve-form figure → {run_curve_form_figure(cfg, fig_dir)}")
    if "support" in args.only:
        print(f"Curve-support figure → {run_curve_support_figure(cfg, fig_dir)}")
    if "sensitivity" in args.only:
        summary = sensitivity_dir(cfg) / "sensitivity_summary.csv"
        if not summary.is_file():
            print(f"no {summary}: run 05_sensitivity.py first")
        else:
            fig_sensitivity(pd.read_csv(summary), fig_dir / "Figure_SI_sensitivity.png")
            summary_df = pd.read_csv(summary)
            pairs = pd.read_csv(summary.with_name("sensitivity_pairs.csv"), dtype={"unit": str})
            fig_sensitivity_nfi(summary_df, pairs, fig_dir / "Figure_SI_sensitivity_nfi.png")


if __name__ == "__main__":
    main()
