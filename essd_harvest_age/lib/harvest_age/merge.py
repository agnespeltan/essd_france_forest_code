"""Join the trends + harvest age with the patch-size fits and the severity (step 02).

Writes two combined Data_clean tables. The rate ``gap_filled`` and
``harvest_age_gap_filled`` are kept; the MLE and severity ``gap_filled`` become
``mle_gap_filled`` / ``severity_gap_filled``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from lib.config import input_path, output_path
from lib.strata import normalize_agent

KEYS = ["ser", "TFV", "agent"]
MLE_COLS = [
    "gap_filled", "model_selected", "alpha_mle", "alpha_se", "lambda", "lambda_se", "uses_lambda",
    "ks", "n_fit", "n_tail", "n_total", "xmin_px", "x_det_ha",
    # hard power law, used by bookkeeping
    "xmax_px", "xmax_ha", "xmax_rule", "hard_xmax_from_trunc", "alpha_hard", "n_fit_hard",
]
SEVERITY_COLS = [
    "gap_filled", "severity_stat", "agb_lost", "agb_lost_error", "relative_agb_lost",
    "relative_agb_lost_error", "q50_before", "q05_after", "q50_after", "mean_before", "mean_after",
    "n_before", "n_after",
]


def _read(path: Path, what: str) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"{what} not found: {path}")
    df = pd.read_csv(path)
    df["ser"] = pd.to_numeric(df["ser"], errors="coerce").astype(int)
    df["TFV"] = pd.to_numeric(df["TFV"], errors="coerce")
    df["agent"] = normalize_agent(df["agent"])
    return df


def _join(left: pd.DataFrame, right: pd.DataFrame, cols: list[str], gap_name: str) -> pd.DataFrame:
    """Left-join ``cols`` of ``right``; their ``gap_filled`` becomes ``gap_name``.
    Columns from an earlier merge are replaced."""
    r = right[KEYS + [c for c in cols if c in right.columns]].rename(columns={"gap_filled": gap_name})
    stale = [c for c in r.columns if c not in KEYS and c in left.columns]
    return left.drop(columns=stale).merge(r, on=KEYS, how="left")


def merge_combined_tables(cfg: dict[str, Any]) -> dict[str, Path]:
    """Write trends + harvest age + MLE, then + severity."""
    trends = _read(output_path(cfg, "trends_with_harvest_age"), "Trends + harvest age (run 01 first)")
    mle = _read(input_path(cfg, "patch_size_mle_csv", "patch_size_mle"), "Patch-size MLE CSV")
    sev = _read(input_path(cfg, "severity_csv", "severity"), "Severity CSV")

    with_mle = _join(trends, mle, MLE_COLS, "mle_gap_filled")
    combined = _join(with_mle, sev, SEVERITY_COLS, "severity_gap_filled")
    paths = {"trends_with_harvest_age_size_freq": output_path(cfg, "trends_with_harvest_age_size_freq"),
             "trends_combined": output_path(cfg, "trends_combined")}
    with_mle.to_csv(paths["trends_with_harvest_age_size_freq"], index=False)
    combined.to_csv(paths["trends_combined"], index=False)

    for name, df in ((paths["trends_with_harvest_age_size_freq"].name, with_mle),
                     (paths["trends_combined"].name, combined)):
        print(f"  {name}: {len(df)} rows, {df.shape[1]} columns")
    for col in ("gap_filled", "harvest_age_gap_filled", "mle_gap_filled", "severity_gap_filled"):
        print(f"  {col}: {combined[col].value_counts(dropna=False).to_dict()}")
    return paths
