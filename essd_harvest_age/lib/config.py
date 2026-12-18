"""Load the YAML configuration and apply defaults."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from lib.constants import (
    DEFAULT_AGE_OFFSET,
    DEFAULT_FINAL_CUT_SHARE,
    DEFAULT_MAX_AGE13,
    DEFAULT_MIN_COUNT,
    DEFAULT_OUTPUTS,
    DEFAULT_TFV_ALIASES,
    DEFAULT_VISIT_INTERVAL,
    PACKAGE_DATA,
)


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config; missing settings and output names take the defaults."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"Config must be a mapping: {config_path}")

    for key, value in (
        ("min_count", DEFAULT_MIN_COUNT),
        ("age_offset", DEFAULT_AGE_OFFSET),
        ("max_age13", DEFAULT_MAX_AGE13),
        ("final_cut_share", DEFAULT_FINAL_CUT_SHARE),
        ("visit_interval_years", DEFAULT_VISIT_INTERVAL),
        ("ser_shrinkage", True),
        ("include_mixtures", True),
        ("tfv_aliases", [list(p) for p in DEFAULT_TFV_ALIASES]),
    ):
        cfg.setdefault(key, value)
    cfg["outputs"] = {**DEFAULT_OUTPUTS, **(cfg.get("outputs") or {})}

    species = cfg.setdefault("species", {})
    species.setdefault("espar_to_tfv", str(PACKAGE_DATA / "espar_to_tfv.csv"))
    species.setdefault("espar_corr_age", str(PACKAGE_DATA / "espar_corr_age.csv"))
    cfg["_config_path"] = str(config_path)
    return cfg


def output_path(cfg: dict[str, Any], key: str) -> Path:
    """``output_dir`` / ``outputs.<key>``."""
    name = cfg["outputs"].get(key)
    if not name:
        raise KeyError(f"Missing outputs.{key} in config")
    return Path(cfg["output_dir"]).expanduser() / name


def input_path(cfg: dict[str, Any], override_key: str, output_key: str) -> Path:
    """An input CSV: explicit ``cfg[override_key]`` if set, else ``output_dir/outputs.<output_key>``."""
    explicit = cfg.get(override_key)
    return Path(explicit).expanduser() if explicit else output_path(cfg, output_key)


def tfv_alias_pairs(cfg: dict[str, Any]) -> list[tuple[int, int]]:
    """(target_tfv, source_tfv) pairs, in the configured order."""
    pairs = []
    for item in cfg.get("tfv_aliases", DEFAULT_TFV_ALIASES):
        if len(item) != 2:
            raise ValueError(f"tfv_aliases entries must be [target, source], got {item}")
        pairs.append((int(item[0]), int(item[1])))
    return pairs
