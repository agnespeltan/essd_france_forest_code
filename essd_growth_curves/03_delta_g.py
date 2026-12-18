#!/usr/bin/env python3
"""Δ_G: align GAMI ages on stand-replacing EFDA ages by matching the full AGB distribution
(see lib/fit/age_shifts.py).

One Δ_G per TFV (species value, or broadleaf / conifer group value) with its quartiles, written
to ``simple.age_shifts`` under output_dir; per-stratum diagnostics go to ``<name>_strata.csv``
next to it. Run before 04_fit_curves.py."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import load_config
from lib.fit.age_shifts import simple_shift_settings
from lib.fit.pipeline import write_delta_g_table


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    args = p.parse_args()
    cfg = load_config(args.config)
    table, diag, out = write_delta_g_table(cfg)
    diag_path = out.with_name(out.stem + "_strata.csv")
    st = simple_shift_settings(cfg)
    npx = diag["n_efda"] >= int(st["delta_g_min_pixels"])
    print(f"strata with a shift: {len(diag)}; >= {st['delta_g_min_pixels']} px: {int(npx.sum())}; "
          f"reliable: {int(diag['reliable'].sum())}")
    print(table.round(1).to_string(index=False))
    print(f"Wrote {len(table)} TFV rows → {out}; strata → {diag_path}")


if __name__ == "__main__":
    main()
