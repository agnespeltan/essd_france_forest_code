"""Shared constants."""

from __future__ import annotations

WEIGHT_NODATA = -9999

# Default keep window for age==0 (override with config disturbance_keep_years).
# Requires latest_disturbance_year_le2021_30m.tif (years ≤ 2021).
EXCLUDED_DIST_YEARS = frozenset({2019, 2020, 2021})
