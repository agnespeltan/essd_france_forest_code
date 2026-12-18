"""The age maps: two published products and the sensitivity runs, with their folders and file names.

Published (main):
  stand          Stand age: GAMI v3.1 cell age on the 30 m grid, GAMI gaps filled by AGB-matched donors, known
                 age (2020 − event year) on stand-replacing EFDA pixels                       → Age_map_stand/
  biomass        Biomass age: AGB inverted on q · S50, q = median pixel ratio per ~1 km block anchored on
                 GAMI (the age at which the growth curve reaches the pixel's AGB)            → Age_map_biomass/
Sensitivity runs (Age_map_sensitivity/):
  stand_gami     stand age without the known ages (GAMI only)                                 → gami/
  species_corrected_gami     stand_gami + Δ_G(TFV): GAMI moved onto the growth curves' age axis            → gami/
  species_corrected_gami_known
                 species_corrected_gami with the known ages (as stand is stand_gami with them)             → gami/
  biomass_qcell  biomass age with one shrunk q per GAMI cell instead of 1 km blocks            → biomass_qcell/
  biomass_q1     biomass age by pure inversion of the P50 curve (q = 1)                        → biomass_q1/
Names before 2026-12-15 (LEGACY): A0k, H1k, A0, A1, A1k, H1, B1.

Files: forest_age_<KEY>_30m.tif (int16 yr, −9999), forest_age_<KEY>_sd_30m.tif (int16 yr),
forest_age_<KEY>_flags_30m.tif and forest_age_<KEY>_sd_flags_30m.tif (uint8, 255 not forest),
forest_age_<KEY>_q_30m.tif (int32 q × 1000, inversion maps with a GAMI q).
"""

from __future__ import annotations

from pathlib import Path

from lib.config import output_dir, product_dir

MAIN = ("stand", "biomass")
SENSITIVITY = ("stand_gami", "species_corrected_gami", "species_corrected_gami_known", "biomass_qcell", "biomass_q1")
ALL = MAIN + SENSITIVITY
INVERSIONS = ("biomass", "biomass_qcell", "biomass_q1")  # curve-inversion maps (steps 05–06)
SENS_DIR = {"stand_gami": "gami", "species_corrected_gami": "gami", "species_corrected_gami_known": "gami", "biomass_qcell": "biomass_qcell",
            "biomass_q1": "biomass_q1"}
TITLE = {"stand": "Stand age", "biomass": "Biomass age", "stand_gami": "Stand age, GAMI only",
         "species_corrected_gami": "Species-corrected GAMI", "species_corrected_gami_known": "Species-corrected GAMI + known ages", "biomass_qcell": "Biomass age, q per cell",
         "biomass_q1": "Biomass age, q = 1"}
LEGACY = {"A0k": "stand", "H1k": "biomass", "A0": "stand_gami", "A1": "species_corrected_gami", "A1k": "species_corrected_gami_known",
          "H1": "biomass_qcell", "B1": "biomass_q1"}  # names before 2026-12-15


def from_legacy(col: str) -> str:
    """Old map name in a column (A0k, A1k_sd, ...) → new name; other columns unchanged."""
    k, _, rest = col.partition("_")
    return LEGACY[k] + ("_" + rest if rest else "") if k in LEGACY else col

NATIVE = "gami_q_native.tif"  # step 03, in the biomass folder: GAMI cell age, raw q; read by steps 04–06 and s1
Q_SOURCE = {"biomass": "gami_q_blocks.tif", "biomass_qcell": "gami_q_shrunk.tif"}  # native q (band 1), steps 04 / s1
A_FLAGS_ALL = "forest_age_gami_flags_30m.tif"  # step 02 flags with the species_corrected_gami bits, in the gami folder


def settings(cfg) -> dict:
    s = dict(stand="Age_map_stand", biomass="Age_map_biomass", sensitivity="Age_map_sensitivity")
    s.update(cfg.get("products") or {})
    return s


def folder(cfg, key: str, window=None, create=True) -> Path:
    """Output folder of map ``key`` [/window_ROW0_COL0] (created unless ``create`` is False)."""
    if key not in ALL:
        raise KeyError(f"unknown age map {key!r} (one of {', '.join(ALL)})")
    s = settings(cfg)
    rel = Path(s[key] if key in MAIN else Path(s["sensitivity"]) / SENS_DIR[key])
    if create:
        return product_dir(cfg, rel, window)
    d = rel if rel.is_absolute() else output_dir(cfg) / rel
    return d / f"window_{window[0]}_{window[1]}" if window else d


def name(key: str, part: str = "", ext: str = "tif") -> str:
    """forest_age_<key>[_<part>]_30m.tif for rasters, forest_age_<key>[_<part>].<ext> otherwise."""
    stem = f"forest_age_{key}" + (f"_{part}" if part else "")
    return f"{stem}_30m.tif" if ext == "tif" else f"{stem}.{ext}"


def path(cfg, key: str, part: str = "", window=None, ext: str = "tif", create=True) -> Path:
    return folder(cfg, key, window, create) / name(key, part, ext)


def native_path(cfg, window=None) -> Path:
    return folder(cfg, "biomass", window) / NATIVE


def q_source_path(cfg, key: str, window=None) -> Path:
    return folder(cfg, key, window) / Q_SOURCE[key]
