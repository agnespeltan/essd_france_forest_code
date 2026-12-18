#!/usr/bin/env python3
"""Validation of the age maps against IGN aggregated age-class tables (never NFI plot data; the maps are not
calibrated on NFI). Maps: stand and biomass (published) and the sensitivity maps that exist (stand_gami, species_corrected_gami, biomass_qcell, biomass_q1).

One pass over the maps builds 1-yr age histograms per map × GRECO (dominant soft weight) × TFV code
(age_hist.npz); the report then compares them with
  - France: validation.ign_national, 20 stand-age classes (area, 95 % CI),
  - per GRECO: validation.ign_greco, 0-19 / 20-39 / 40-59 / 60+ (point shares),
  - per TFV group and main species: validation.ign_species, same 4 classes (point shares).
Distance: TVD = ½ Σ |share map − share IGN| (pp). Details: lib/validation/compare.py.

Outputs in output_dir/validation.out_dir (Age_map_validation_nfi): age_hist.npz, age_maps_vs_ign_{france,greco,tfv}.csv,
age_maps_vs_ign_report.txt, age_maps_vs_ign_france_greco.png, age_maps_vs_ign_tfv.png.

  python3 07_validate_age_maps_ign.py
  python3 07_validate_age_maps_ign.py --report-only     # reuse age_hist.npz
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cli import parser  # noqa: E402
from lib.config import load_config  # noqa: E402
from lib.validation import compare  # noqa: E402


def main() -> None:
    p = parser(__doc__, window=False)
    p.add_argument("--report-only", action="store_true", help="reuse age_hist.npz, skip the pass over the maps")
    a = p.parse_args()
    compare.run(load_config(a.config), tabulate_maps=not a.report_only)


if __name__ == "__main__":
    main()
