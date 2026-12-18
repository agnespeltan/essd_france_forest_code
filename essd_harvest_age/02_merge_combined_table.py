#!/usr/bin/env python3
"""02 — Join trends + harvest age with the patch-size fits and the severity.

Writes disturbance_trends_with_harvest_age_and_size_frequency.csv and
disturbance_trends_with_harvest_age_size_frequency_and_severity.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.cli import parse_config  # noqa: E402
from lib.harvest_age.merge import merge_combined_tables  # noqa: E402


def _args(p) -> None:
    p.add_argument("--mle-csv", type=Path, help="patch_size_selected_mle.csv (default: in output_dir)")
    p.add_argument("--severity-csv", type=Path, help="disturbance_severity.csv (default: in output_dir)")


if __name__ == "__main__":
    cfg, args = parse_config(__doc__, _args)
    if args.mle_csv:
        cfg["patch_size_mle_csv"] = str(args.mle_csv)
    if args.severity_csv:
        cfg["severity_csv"] = str(args.severity_csv)
    print("=== 02 merge combined tables ===")
    merge_combined_tables(cfg)
