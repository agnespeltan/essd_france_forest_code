#!/usr/bin/env python3
"""Run the whole pipeline: 00 → 01 → 02 → 03 → 04.

  python3 run_all.py                  # everything
  python3 run_all.py --start-at 01    # reuse the NFI tables of an earlier 00
  python3 run_all.py --skip 03        # e.g. without the sensitivity
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.cli import parse_config  # noqa: E402
from lib.figures.fig_harvest_age import make_figures  # noqa: E402
from lib.harvest_age.attach import attach_harvest_age  # noqa: E402
from lib.harvest_age.merge import merge_combined_tables  # noqa: E402
from lib.harvest_age.sensitivity import run_sensitivity  # noqa: E402
from lib.nfi.harvest_ages import build_harvest_ages  # noqa: E402

STEPS = {
    "00": ("NFI harvest-age tables", build_harvest_ages),
    "01": ("attach mean harvest age", attach_harvest_age),
    "02": ("merge combined tables", merge_combined_tables),
    "03": ("harvest-age sensitivity", run_sensitivity),
    "04": ("figures", make_figures),
}


def _args(p) -> None:
    p.add_argument("--start-at", choices=list(STEPS), default="00")
    p.add_argument("--skip", nargs="*", choices=list(STEPS), default=[])


if __name__ == "__main__":
    cfg, args = parse_config(__doc__, _args)
    for step, (label, fn) in STEPS.items():
        if step >= args.start_at and step not in args.skip:
            print(f"=== {step} {label} ===")
            fn(cfg)
