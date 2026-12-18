#!/usr/bin/env python3
"""Build annual patch stats from the multilayer disturbance-agent stack."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import load_config
from lib.raster.patches import ALL_PATCH_VARIANTS, build_patches


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--max-polygons", type=int, default=None, help="Smoke test: first N SER polygons")
    p.add_argument(
        "--patch-tfv-mode",
        choices=("split", "majority"),
        default=None,
        help="split: patches cut at TFV boundaries (published); majority: one patch per "
        "agent-connected component, assigned its majority TFV (writes *_majority.parquet)",
    )
    p.add_argument(
        "--min-dnbr", type=float, default=None,
        help="Sensitivity: drop pixels whose latest event has ΔNBR below this (writes *_dnbrNN.parquet)",
    )
    p.add_argument(
        "--all-variants", action="store_true",
        help="One pass for the published patches, *_majority and the ΔNBR sensitivity "
        "(*_dnbr10, *_dnbr27, *_dnbr44)",
    )
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.workers is not None:
        cfg["workers"] = args.workers
    if args.patch_tfv_mode is not None:
        cfg["patch_tfv_mode"] = args.patch_tfv_mode
    if args.min_dnbr is not None:
        cfg["patch_min_dnbr"] = args.min_dnbr
    variants = ALL_PATCH_VARIANTS if args.all_variants else None
    path = build_patches(cfg, max_polygons=args.max_polygons, variants=variants)
    print(f"Done: {path}")


if __name__ == "__main__":
    main()
