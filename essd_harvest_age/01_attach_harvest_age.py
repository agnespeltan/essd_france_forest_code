#!/usr/bin/env python3
"""01 — Attach the mean harvest age to the disturbance trend cells.

TFV×SER (shrunk toward TFV×GRECO) → TFV×GRECO → national TFV, with species aliases for
sparse TFVs; gap-filled cells get an extra fill SD. Writes mean_harvest_age.csv,
disturbance_trends_with_harvest_age.csv and mean_harvest_age_coverage.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.cli import parse_config  # noqa: E402
from lib.harvest_age.attach import attach_harvest_age  # noqa: E402

if __name__ == "__main__":
    cfg, _ = parse_config(__doc__)
    print("=== 01 attach mean harvest age ===")
    attach_harvest_age(cfg)
