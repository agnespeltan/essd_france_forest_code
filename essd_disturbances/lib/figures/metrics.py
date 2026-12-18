"""Per-row disturbance values and SEs (2020 levels, slopes, disturbed area, total loss).

Shared by the figures (08) and η² (07), so both use the same 2020-level rule and the same
severity conversion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lib.figures.common import (
    _PATCH_PIXEL_AREA_HA,
    _REL_AGBD_COLUMNS,
    AGBD_LOSS_COLUMN,
    AGBD_LOSS_ERROR_COLUMN,
    AGBD_LOSS_MAP_SIGMA_MG_HA,
    CARBON_FRACTION,
    INCLUDE_AGB_MAP_ERROR,
    PATCH_COUNT_WEIGHT_COLUMN,
    RATE_X_SEVERITY_COLUMN,
    RATE_X_SEVERITY_ERROR_COLUMN,
)
from lib.levels import DEFAULT_LEVEL_MODE, _fitted_or_fallback, x_mean_column


def to_carbon_severity(df, *, fill_missing=False, clip_relative=True):
    """Severity from Mg ha⁻¹ biomass (04 CSV) to MgC ha_D⁻¹ (× ``CARBON_FRACTION``), in place.

    The 04 SE is the spatial block bootstrap; AGB-map error is added only when
    ``INCLUDE_AGB_MAP_ERROR`` is on. ``fill_missing`` sets missing severity / SE to 0
    (η²); ``clip_relative`` clamps relative severity to [0, 100] % (figures).
    """
    if AGBD_LOSS_COLUMN not in df.columns:
        return df
    sev = pd.to_numeric(df[AGBD_LOSS_COLUMN], errors='coerce')
    if fill_missing:
        sev = sev.fillna(0.0)
    df[AGBD_LOSS_COLUMN] = (sev * CARBON_FRACTION).clip(lower=0.0)
    if AGBD_LOSS_ERROR_COLUMN in df.columns:
        err = pd.to_numeric(df[AGBD_LOSS_ERROR_COLUMN], errors='coerce')
        if fill_missing:
            err = err.fillna(0.0)
        if INCLUDE_AGB_MAP_ERROR:
            err = np.sqrt(err ** 2 + AGBD_LOSS_MAP_SIGMA_MG_HA ** 2)
        df[AGBD_LOSS_ERROR_COLUMN] = np.maximum(err * CARBON_FRACTION, 0.0)
    if clip_relative:
        _clip_relative_agbd_pct(df)
    return df


def add_row_metrics(df, *, year_start, level_mode=DEFAULT_LEVEL_MODE):
    """Value and standard error of every disturbance quantity, one row at a time.

    Adds the 2020 rate and mean fragment size (``lib.levels`` rule, per agent), their slopes
    and level–slope covariances, the disturbed area in 2020 and the fragment-count weight;
    with severity present (MgC ha_D⁻¹, see ``to_carbon_severity``), also rate × severity
    and the total loss ``lost_agb`` (MtC) with its SE and severity-only SE part.
    """
    level, level_se, slope, slope_se, cov = _fitted_or_fallback(
        df['trend_disturbance_rate'],
        df['intercept_disturbance_rate'], df['slope_disturbance_rate'],
        df['intercept_std_disturbance_rate'], df['slope_std_disturbance_rate'],
        df['mean_disturbance_rate'], df['mean_std_disturbance_rate'],
        x_mean_column(df, 'disturbance_rate'),
        year_start=year_start, invalid_below=0.0, fallback_floor=0.0,
        level_mode=level_mode, agent=df.get('agent'),
    )
    df['disturbance_rate_2020'] = level
    df['disturbance_rate_2020_error'] = level_se
    df['d_area_2020_perc'] = level * 100.0
    df['d_area_2020_error_perc'] = level_se * 100.0
    df['d_area_2020'] = level * df['total_area'].fillna(0.0).to_numpy(dtype=float) * 1e6
    df['d_area_2020_error'] = level_se * df['total_area'].fillna(0.0).to_numpy(dtype=float) * 1e6
    df['slope_pp'] = slope * 100.0
    df['slope_pp_err'] = slope_se * 100.0
    df['d_area_level_slope_cov'] = cov * 100.0 ** 2

    level_px, level_px_se, slope_px, slope_px_se, cov_px = _fitted_or_fallback(
        df['trend_mean_patch_size'],
        df['intercept_mean_patch_size'], df['slope_mean_patch_size'],
        df['intercept_std_mean_patch_size'], df['slope_std_mean_patch_size'],
        # Patch level: median (quiet years are NaN, so excluded); rate keeps the mean.
        df['median_mean_patch_size'], df['median_std_mean_patch_size'],
        x_mean_column(df, 'mean_patch_size'),
        year_start=year_start, invalid_below=1.0, fallback_floor=1.0,
        level_mode=level_mode, agent=df.get('agent'),
    )
    ha = _PATCH_PIXEL_AREA_HA
    df['mean_patch_size_2020'] = level_px * ha
    df['mean_patch_size_2020_error'] = level_px_se * ha
    df['slope_patch_ha'] = slope_px * ha
    df['slope_patch_ha_err'] = slope_px_se * ha
    df['patch_level_slope_cov'] = cov_px * ha ** 2
    # Weight for patch-size means: number of patches in 2020 (disturbed ha / ha per patch),
    # so an aggregated mean patch size is Σ disturbed area / Σ patches.
    df[PATCH_COUNT_WEIGHT_COLUMN] = np.where(
        df['mean_patch_size_2020'] > 0, df['d_area_2020'] / df['mean_patch_size_2020'], 0.0,
    )

    if AGBD_LOSS_COLUMN not in df.columns:
        return df
    severity = df[AGBD_LOSS_COLUMN].fillna(0.0).to_numpy(dtype=float)
    severity_se = (
        df[AGBD_LOSS_ERROR_COLUMN].fillna(0.0).to_numpy(dtype=float)
        if AGBD_LOSS_ERROR_COLUMN in df.columns else np.zeros(len(df))
    )
    rate = df['disturbance_rate_2020'].to_numpy(dtype=float)
    rate_se = df['disturbance_rate_2020_error'].to_numpy(dtype=float)
    area = df['total_area'].fillna(0.0).to_numpy(dtype=float)
    sig_area = severity * rate_se * area
    sig_loss = severity_se * rate * area
    df['lost_agb'] = np.maximum(severity * rate * area, 0.0)
    df['lost_agb_error'] = np.sqrt(sig_area ** 2 + sig_loss ** 2)
    df['lost_agb_error_severity'] = sig_loss  # severity part only (national series SE)
    df[RATE_X_SEVERITY_COLUMN] = np.maximum(severity * rate, 0.0)
    df[RATE_X_SEVERITY_ERROR_COLUMN] = np.sqrt((severity * rate_se) ** 2 + (rate * severity_se) ** 2)
    return df


def add_row_trend_ratios(df):
    """Row-level relative trends, 100 × slope / 2020 level, with delta-method SEs (η²).

    The figures form relative trends after aggregation instead (ratio of means).
    """
    df['d_area_evolution_perc'] = _row_ratio_pct(df['slope_pp'], df['d_area_2020_perc'])
    df['d_area_evolution_perc_se'] = _row_ratio_pct_se(
        df['slope_pp'], df['slope_pp_err'], df['d_area_2020_perc'], df['d_area_2020_error_perc'],
        cov=df['d_area_level_slope_cov'],
    )
    df['mean_patch_size_evolution_perc'] = _row_ratio_pct(
        df['slope_patch_ha'], df['mean_patch_size_2020'],
    )
    df['mean_patch_size_evolution_perc_se'] = _row_ratio_pct_se(
        df['slope_patch_ha'], df['slope_patch_ha_err'],
        df['mean_patch_size_2020'], df['mean_patch_size_2020_error'],
        cov=df['patch_level_slope_cov'],
    )
    return df


def _row_ratio_pct(slope, level):
    slope = np.asarray(slope, dtype=float)
    level = np.asarray(level, dtype=float)
    out = np.full(slope.shape, np.nan, dtype=float)
    ok = np.isfinite(slope) & np.isfinite(level) & (level > 0)
    out[ok] = 100.0 * slope[ok] / level[ok]
    return out


def _row_ratio_pct_se(slope, slope_se, level, level_se, cov=None):
    slope = np.asarray(slope, dtype=float)
    slope_se = np.asarray(slope_se, dtype=float)
    level = np.asarray(level, dtype=float)
    level_se = np.asarray(level_se, dtype=float)
    cov = np.zeros_like(slope) if cov is None else np.asarray(cov, dtype=float)
    out = np.full(slope.shape, np.nan, dtype=float)
    ok = (
        np.isfinite(slope) & np.isfinite(slope_se) & np.isfinite(level) & np.isfinite(level_se)
        & (level > 0) & (slope_se >= 0) & (level_se >= 0)
    )
    s, ss, L, sL, c = slope[ok], slope_se[ok], level[ok], level_se[ok], cov[ok]
    cap = ss * sL
    c = np.clip(c, -cap, cap)
    var = (
        (100.0 / L) ** 2 * ss**2
        + (100.0 * s / L**2) ** 2 * sL**2
        - 2.0 * (100.0 / L) * (100.0 * s / L**2) * c
    )
    out[ok] = np.sqrt(np.maximum(var, 0.0))
    return out


def _clip_relative_agbd_pct(df, columns=None):
    """Clamp relative AGB loss (%) to [0, 100]. Standard errors are clipped at 0 only."""
    cols = columns if columns is not None else _REL_AGBD_COLUMNS
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce').clip(lower=0.0, upper=100.0)
        err = f'{col}_error'
        if err in df.columns:
            df[err] = pd.to_numeric(df[err], errors='coerce').clip(lower=0.0)
    return df
