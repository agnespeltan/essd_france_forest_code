"""Sensitivity of the growth curves, scored against the NFI age-class means (05_sensitivity.py).

Config block ``sensitivity`` (see config.example.yaml); the NFI tables and TFV areas come from
``figures.nfi_greco_csv``, ``figures.nfi_species_csv`` and ``figures.area_parquet``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from lib.paths import output_dir

NFI_KEYS = ("nfi_greco_csv", "nfi_species_csv", "area_parquet")


def sensitivity_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    return cfg.get("sensitivity") or {}


def sensitivity_dir(cfg: dict[str, Any]) -> Path:
    """Root folder of the runs (``sensitivity.out_dir``, relative to output_dir)."""
    sub = Path(sensitivity_cfg(cfg).get("out_dir", "sensitivity")).expanduser()
    return sub if sub.is_absolute() else output_dir(cfg) / sub


def nfi_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    figs = cfg.get("figures") or {}
    missing = [k for k in NFI_KEYS if not figs.get(k)]
    if missing:
        raise SystemExit(f"sensitivity tests need figures.{', figures.'.join(missing)} in the config")
    return {k: Path(figs[k]).expanduser() for k in NFI_KEYS}
