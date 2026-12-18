"""Shared scientific constants for the growth-curve pipeline."""

# TFV labels never fitted or written to the curve tables.
DEFAULT_EXCLUDED_TFV = frozenset({"0", "400", "forest", "504", "506"})

# Quantiles fitted for each TFV × GRECO (as fractions).
FIT_QUANTILES = (0.25, 0.50, 0.75)

# ---------------------------------------------------------------------------
# Gap-fill geography
# ---------------------------------------------------------------------------
# Local fits are kept only if min(R2_25, R2_50, R2_75) > r2_min (config).
# Missing TFV×GRECO with area > 0 are then filled in this order:
#
#   1. GROUP   — same GRECO_GROUPS entry; donor = largest-area kept fit
#   2. CLIMATE — GRECO_CLIMATE_DONOR[target letter] if that donor has a kept fit
#   3. else leave missing
#
GRECO_GROUPS = {
    # Oceanic
    "A": "Oceanic",
    "B": "Oceanic",
    "C": "Oceanic",
    "F": "Oceanic",
    # Mountainous
    "D": "Mountainous",
    "E": "Mountainous",
    "G": "Mountainous",
    "H": "Mountainous",
    "I": "Mountainous",
    # Mediterranean
    "J": "Mediterranean",
    "K": "Mediterranean",
}

# Rule 2 donors (target GRECO letter → climate-neighbor letter).
GRECO_CLIMATE_DONOR = {
    "J": "F",  # Mediterranean → Sud-Ouest océanique
    "K": "F",
    "B": "G",  # Oceanic leftovers (e.g. spruce) → Massif Central
    "F": "G",
}

# Map fit target names (config) → column prefix in the stats parquets.
TARGET_COLUMN_PREFIX = {
    "agb": "biomasseM",
}


# ---------------------------------------------------------------------------
# TFV groups (figures; broadleaf / conifer fallback of Δ_G)
# ---------------------------------------------------------------------------
TFV_GROUP = {
    1.0: "Pure deciduous",
    6.0: "Pure deciduous",
    9.0: "Pure deciduous",
    10.0: "Pure deciduous",
    14.0: "Pure deciduous",
    19.0: "Pure deciduous",
    49.0: "Pure deciduous",
    100.0: "Mixed deciduous",
    111.0: "Mixed deciduous",
    51.0: "Pure conifers",
    52.0: "Pure conifers",
    53.0: "Pure conifers",
    57.0: "Pure conifers",
    58.0: "Pure conifers",
    61.0: "Pure conifers",
    63.0: "Pure conifers",
    64.0: "Pure conifers",
    81.0: "Pure conifers",
    80.0: "Mixed conifers",
    90.0: "Mixed conifers",
    91.0: "Pure conifers",
    200.0: "Mixed conifers",
    222.0: "Mixed conifers",
    310.0: "Mixed deciduous",
    320.0: "Mixed conifers",
    401.0: "Mixed deciduous",
    402.0: "Mixed conifers",
    403.0: "Mixed deciduous",
}


def tfv_broad_group(tfv) -> str:
    """'broadleaf' (pure / mixed deciduous) or 'conifer' (pure / mixed conifers).

    Raises KeyError for a TFV missing from TFV_GROUP (no silent default)."""
    group = TFV_GROUP[float(tfv)]
    return "conifer" if "conifer" in group.lower() else "broadleaf"
