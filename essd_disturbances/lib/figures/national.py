"""National and regional aggregation of the per-row disturbance values and their SEs.

Means are weighted (``_weight_col_for_value``: disturbed area for severity, fragment count
for fragment size, forest area otherwise) with TFV-block SEs (errors correlated within a
TFV, independent across TFVs). Relative trends are 100 × mean(slope) / mean(2020 level).
Agents whose 2020 level is the period mean take their national rate SE from the national
annual series (``lib/trends/national.py``). The rate–severity covariance is not propagated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lib.figures.metrics import _clip_relative_agbd_pct
from lib.levels import DEFAULT_LEVEL_MODE, level_basis, mode_for_agent
from lib.figures.common import (
    _REL_AGBD_CONS,
    _REL_AGBD_STD,
    AGBD_LOSS_COLUMN,
    AGBD_LOSS_ERROR_COLUMN,
    MEAN_HARVEST_AGE_COLUMN,
    MEAN_HARVEST_AGE_ERROR_COLUMN,
    NATIONAL_CI_Z_95,
    PATCH_COUNT_WEIGHT_COLUMN,
    RATE_X_SEVERITY_COLUMN,
    RATE_X_SEVERITY_ERROR_COLUMN,
    RATIO_OF_MEANS_SPECS,
    RELATIVE_AGBD_LOSS_COLUMN,
    RELATIVE_AGBD_LOSS_ERROR_COLUMN,
    TFV_COL,
)


def _group_df_for_national_se(df, tfv_col=TFV_COL):
    """Restore TFV when groupby(..., include_groups=False) dropped it."""
    work = df.copy()
    key = getattr(df, 'name', None)
    if tfv_col not in work.columns and key is not None and not isinstance(key, tuple):
        work[tfv_col] = key
    missing = [c for c in (tfv_col,) if c not in work.columns]
    if missing:
        raise KeyError(
            f'{missing} required for TFV-block SE; use include_groups=True in groupby '
            f'or pass a slice that still contains {tfv_col!r}.'
        )
    return work


def var_sum_oneway_block(sig, groups, row_weights=None):
    """Variance of a sum with one shared shock inside each group: (Σ w_i σ_i)²."""
    sig = np.asarray(sig, dtype=float)
    if row_weights is None:
        w = np.ones_like(sig)
    else:
        w = np.asarray(row_weights, dtype=float)
        if w.shape != sig.shape:
            raise ValueError('row_weights must match sig length')
    v = 0.0
    for _, idx in pd.Series(sig).groupby(groups).groups.items():
        v += float((sig[idx] * w[idx]).sum() ** 2)
    return v


def stderr_area_weighted_mean_tfv_block(df_subset, sigma_col=None, weight_col='total_area',
                                        tfv_col=TFV_COL):
    """SE of an area-weighted mean when row errors share one shock within each TFV."""
    if sigma_col is None:
        sigma_col = f'{AGBD_LOSS_COLUMN}_error'
    work = _group_df_for_national_se(df_subset, tfv_col=tfv_col)
    w = work[weight_col].fillna(0).to_numpy(dtype=float)
    sig = np.maximum(work[sigma_col].fillna(0).to_numpy(dtype=float), 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return np.nan
    v_sum = var_sum_oneway_block(sig, work[tfv_col].to_numpy(), row_weights=w)
    return float(np.sqrt(v_sum) / w_sum)


def _mean_tfv(df, value_col, sigma_col, weight_col=None, tfv_col=TFV_COL):
    """Weighted mean and its TFV-block SE, from row-level values and errors.

    ``weight_col`` defaults to ``_weight_col_for_value(value_col)``: disturbed area for
    severity, patch count for patch size, forest area otherwise.
    """
    if weight_col is None:
        weight_col = _weight_col_for_value(value_col)
    work = _group_df_for_national_se(df, tfv_col=tfv_col)
    w = work[weight_col].fillna(0).to_numpy(dtype=float)
    x = work[value_col].fillna(0).to_numpy(dtype=float)
    if float(np.sum(w)) <= 0:
        return np.nan, np.nan
    mean = float(np.average(x, weights=w))
    se = stderr_area_weighted_mean_tfv_block(
        work, sigma_col=sigma_col, weight_col=weight_col, tfv_col=tfv_col,
    )
    return mean, se


def _cov_area_weighted_means(df, cov_col, weight_col='total_area', tfv_col=TFV_COL):
    """Cov of two area-weighted means from within-row covariances.

    cov_col is (YEAR_REF − year_start − x_mean)·σ_slope² on rows that keep the fitted
    line, else 0 (lib/levels.py). It is ≥ 0 when the fitted years are centred before
    YEAR_REF, which the ≥ min_years_ser gate guarantees for year_start 1999; a negative
    value (later start years) is floored at 0 here.
    Inside a TFV the slope shocks are one shared shock, so the covariance of the
    weighted sums is (Σ w_i √cov_i)².
    """
    work = _group_df_for_national_se(df, tfv_col=tfv_col).reset_index(drop=True)
    w = work[weight_col].fillna(0).to_numpy(dtype=float)
    cov = np.maximum(work[cov_col].fillna(0).to_numpy(dtype=float), 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return 0.0
    sqrt_cov = np.sqrt(cov)
    v = 0.0
    for _, idx in pd.Series(sqrt_cov).groupby(work[tfv_col].to_numpy()).groups.items():
        ii = np.asarray(list(idx), dtype=int)
        v += float((w[ii] * sqrt_cov[ii]).sum() ** 2)
    return v / w_sum ** 2


def ratio_of_means_stats(df, slope_col, slope_se_col, level_col, level_se_col, cov_col,
                         tfv_col=TFV_COL):
    """100 × mean(slope) / mean(2020 level) and the delta-method SE, including covariance.

    Slope and level use the level's weight (patch count for patch size, forest area for rate).
    """
    weight_col = _weight_col_for_value(level_col)
    s, se_s = _mean_tfv(df, slope_col, slope_se_col, weight_col=weight_col, tfv_col=tfv_col)
    level, se_level = _mean_tfv(df, level_col, level_se_col, weight_col=weight_col, tfv_col=tfv_col)
    if not np.isfinite(level) or level <= 0 or not np.isfinite(s):
        return 0.0, 0.0
    se_s = 0.0 if not np.isfinite(se_s) else float(se_s)
    se_level = 0.0 if not np.isfinite(se_level) else float(se_level)
    cov = _cov_area_weighted_means(df, cov_col, weight_col=weight_col, tfv_col=tfv_col)
    cap = se_s * se_level
    cov = float(np.clip(cov, -cap, cap))
    ratio = 100.0 * s / level
    var = (
        (100.0 / level) ** 2 * se_s ** 2
        + (100.0 * s / level ** 2) ** 2 * se_level ** 2
        - 2.0 * (100.0 / level) * (100.0 * s / level ** 2) * cov
    )
    return float(ratio), float(np.sqrt(max(var, 0.0)))


def se_lost_agb_national(df, tfv_col=TFV_COL, error_col='lost_agb_error'):
    """SE of the sum of lost biomass (MtC): TFV-block of the row-level flux errors."""
    work = _group_df_for_national_se(df, tfv_col=tfv_col)
    sig = np.maximum(work[error_col].fillna(0).to_numpy(dtype=float), 0.0)
    return float(np.sqrt(var_sum_oneway_block(sig, work[tfv_col].to_numpy())))


def _weight_col_for_value(value_col):
    """Weight for aggregating a per-row value across SERs / TFVs.

    Severity is per disturbed hectare → disturbed area in 2020 (rate × forest area).
    Patch size is per patch → patch count in 2020. Rates and everything else → forest area.
    """
    if value_col in (AGBD_LOSS_COLUMN, RELATIVE_AGBD_LOSS_COLUMN, _REL_AGBD_STD, _REL_AGBD_CONS):
        return 'd_area_2020'
    if value_col == 'mean_patch_size_2020':
        return PATCH_COUNT_WEIGHT_COLUMN
    return 'total_area'


def _sigma_col_for_value(value_col):
    """Default per-row sigma column for area-weighted means."""
    known = {
        'd_area_2020_perc': 'd_area_2020_error_perc',
        'd_area_evolution_perc': 'd_area_evolution_error_perc',
        'mean_patch_size_2020': 'mean_patch_size_2020_error',
        'mean_patch_size_evolution_perc': 'mean_patch_size_evolution_error_perc',
        'slope_pp': 'slope_pp_err',
        'slope_patch_ha': 'slope_patch_ha_err',
        AGBD_LOSS_COLUMN: AGBD_LOSS_ERROR_COLUMN,
        RELATIVE_AGBD_LOSS_COLUMN: RELATIVE_AGBD_LOSS_ERROR_COLUMN,
        RATE_X_SEVERITY_COLUMN: RATE_X_SEVERITY_ERROR_COLUMN,
        MEAN_HARVEST_AGE_COLUMN: MEAN_HARVEST_AGE_ERROR_COLUMN,
    }
    if value_col in known:
        return known[value_col]
    return f'{value_col}_error'


def _harvest_age_positive_subset(df):
    """Rows with a positive mean harvest age, its error, and forest area."""
    cols = [MEAN_HARVEST_AGE_COLUMN, MEAN_HARVEST_AGE_ERROR_COLUMN, 'total_area', TFV_COL]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        return df.iloc[0:0].copy()
    work = df[cols].copy()
    return work[
        np.isfinite(work[MEAN_HARVEST_AGE_COLUMN]) & (work[MEAN_HARVEST_AGE_COLUMN] > 0)
        & np.isfinite(work[MEAN_HARVEST_AGE_ERROR_COLUMN]) & (work[MEAN_HARVEST_AGE_ERROR_COLUMN] >= 0)
        & (work['total_area'] > 0)
    ]


def _harvest_age_mean_subset(df):
    """Rows with a positive mean harvest age and forest area."""
    cols = [MEAN_HARVEST_AGE_COLUMN, 'total_area']
    if any(c not in df.columns for c in cols):
        return df.iloc[0:0].copy()
    work = df[cols].copy()
    return work[
        np.isfinite(work[MEAN_HARVEST_AGE_COLUMN]) & (work[MEAN_HARVEST_AGE_COLUMN] > 0)
        & (work['total_area'] > 0)
    ]


def national_area_weighted_mean_stderr(df, value_col, sigma_col=None, tfv_col=TFV_COL,
                                       weight_col=None):
    """Weighted mean (weight from ``_weight_col_for_value``) and TFV-block SE."""
    if sigma_col is None:
        sigma_col = _sigma_col_for_value(value_col)
    return _mean_tfv(df, value_col, sigma_col, weight_col=weight_col, tfv_col=tfv_col)


def national_agbd_loss_mean_stderr(df, tfv_col=TFV_COL):
    """Area-weighted mean AGBD loss (MgC ha$_\mathrm{D}^{-1}$) and its TFV-block SE."""
    return national_area_weighted_mean_stderr(df, AGBD_LOSS_COLUMN, tfv_col=tfv_col)


def national_relative_agbd_loss_mean_stderr(df, tfv_col=TFV_COL):
    """Area-weighted mean relative AGBD loss (%) and its TFV-block SE."""
    return national_area_weighted_mean_stderr(df, RELATIVE_AGBD_LOSS_COLUMN, tfv_col=tfv_col)


def national_mean_patch_size_mean_stderr(df, tfv_col=TFV_COL):
    """Area-weighted mean patch size (ha) and its TFV-block SE."""
    return national_area_weighted_mean_stderr(
        df, 'mean_patch_size_2020', 'mean_patch_size_2020_error', tfv_col=tfv_col,
    )


def national_rate_evolution_mean_stderr(df, tfv_col=TFV_COL):
    """100 × mean(rate slope) / mean(2020 rate), with the TFV-block delta-method SE."""
    return ratio_of_means_stats(
        df, *RATIO_OF_MEANS_SPECS['d_area_evolution_perc'], tfv_col=tfv_col,
    )


def national_mean_patch_size_evolution_mean_stderr(df, tfv_col=TFV_COL):
    """100 × mean(patch slope) / mean(2020 patch size), with the TFV-block delta-method SE."""
    return ratio_of_means_stats(
        df, *RATIO_OF_MEANS_SPECS['mean_patch_size_evolution_perc'], tfv_col=tfv_col,
    )


def _clip_national_ci_bounds(table, z=NATIONAL_CI_Z_95):
    """Clip 95% CIs to physically valid ranges (normal SE can exceed [0, value])."""
    bounds = {
        'Disturbance rate (natural)': (0.0, 100.0),
        'Disturbance rate (harvest)': (0.0, 100.0),
        'Mean fragment size (natural)': (0.0, None),
        'Mean fragment size (harvest)': (0.0, None),
        'Severity (natural)': (0.0, None),
        'Severity (harvest)': (0.0, None),
        'Relative severity (natural)': (0.0, 100.0),
        'Relative severity (harvest)': (0.0, 100.0),
        'Harvest total AGB loss': (0.0, None),
        'Natural total AGB loss': (0.0, None),
        'Total AGB loss': (0.0, None),
    }
    lo = table['value'] - z * table['se']
    hi = table['value'] + z * table['se']
    for comp, (lo_b, hi_b) in bounds.items():
        mask = table['component'] == comp
        if lo_b is not None:
            lo.loc[mask] = lo.loc[mask].clip(lower=lo_b)
        if hi_b is not None:
            hi.loc[mask] = hi.loc[mask].clip(upper=hi_b)
    return lo, hi


def _series_rate_se(agent, df, rate, rate_se, flux, flux_se, *, level_mode, national_rate_rel_se):
    """(rate, rate SE, flux SE) with the national-series SE where it applies."""
    rel = (national_rate_rel_se or {}).get(agent)
    if mode_for_agent(level_mode, agent) != 'period_mean' or rel is None or not np.isfinite(rel):
        return rate, rate_se, flux_se
    se_sev = se_lost_agb_national(df, error_col='lost_agb_error_severity')
    return rate, rate * rel, float(np.sqrt((flux * rel) ** 2 + se_sev ** 2))


def build_national_uncertainty_table(natural_df, harvest_df, *, level_mode=DEFAULT_LEVEL_MODE,
                                     national_rate_rel_se=None, year_start=None, year_end=None):
    """National harvest/natural budget from row-level values and the aggregation rules above.

    With ``year_start`` and ``year_end``, a ``basis`` column says what each level is
    (``lib.levels.level_basis``: trend-based 2020 estimate or period mean / median).
    """
    nat_rate, nat_rate_se = national_area_weighted_mean_stderr(
        natural_df, 'd_area_2020_perc', 'd_area_2020_error_perc',
    )
    harv_rate, harv_rate_se = national_area_weighted_mean_stderr(
        harvest_df, 'd_area_2020_perc', 'd_area_2020_error_perc',
    )
    nat_patch, nat_patch_se = national_mean_patch_size_mean_stderr(natural_df)
    harv_patch, harv_patch_se = national_mean_patch_size_mean_stderr(harvest_df)
    nat_ptev, nat_ptev_se = national_mean_patch_size_evolution_mean_stderr(natural_df)
    harv_ptev, harv_ptev_se = national_mean_patch_size_evolution_mean_stderr(harvest_df)
    nat_rtev, nat_rtev_se = national_rate_evolution_mean_stderr(natural_df)
    harv_rtev, harv_rtev_se = national_rate_evolution_mean_stderr(harvest_df)
    nat_agbd, nat_agbd_se = national_agbd_loss_mean_stderr(natural_df)
    harv_agbd, harv_agbd_se = national_agbd_loss_mean_stderr(harvest_df)
    nat_rel_agbd, nat_rel_agbd_se = national_relative_agbd_loss_mean_stderr(natural_df)
    harv_rel_agbd, harv_rel_agbd_se = national_relative_agbd_loss_mean_stderr(harvest_df)
    nat_flux = float(natural_df['lost_agb'].fillna(0).sum())
    se_nat = se_lost_agb_national(natural_df)
    cc = float(harvest_df['lost_agb'].fillna(0).sum())
    se_cc = se_lost_agb_national(harvest_df)
    # Period-mean agents: national rate SE from the national annual series (one shared
    # shock across strata); total loss SE = rate part (series) ⊕ severity part (cells).
    nat_rate, nat_rate_se, se_nat = _series_rate_se('natural', natural_df, nat_rate, nat_rate_se, nat_flux, se_nat,
                                                   level_mode=level_mode, national_rate_rel_se=national_rate_rel_se)
    harv_rate, harv_rate_se, se_cc = _series_rate_se('harvest', harvest_df, harv_rate, harv_rate_se, cc, se_cc,
                                                     level_mode=level_mode, national_rate_rel_se=national_rate_rel_se)
    total_flux = nat_flux + cc
    total_se = float(np.sqrt(se_cc ** 2 + se_nat ** 2))
    table = pd.DataFrame([
        {'component': 'Disturbance rate (natural)', 'value': nat_rate, 'se': nat_rate_se, 'unit': '%'},
        {'component': 'Disturbance rate (harvest)', 'value': harv_rate, 'se': harv_rate_se, 'unit': '%'},
        {'component': 'Rate trend (natural)', 'value': nat_rtev, 'se': nat_rtev_se, 'unit': '%/yr'},
        {'component': 'Rate trend (harvest)', 'value': harv_rtev, 'se': harv_rtev_se, 'unit': '%/yr'},
        {'component': 'Mean fragment size (natural)', 'value': nat_patch, 'se': nat_patch_se, 'unit': 'ha'},
        {'component': 'Mean fragment size (harvest)', 'value': harv_patch, 'se': harv_patch_se, 'unit': 'ha'},
        {'component': 'Fragment size trend (natural)', 'value': nat_ptev, 'se': nat_ptev_se, 'unit': '%/yr'},
        {'component': 'Fragment size trend (harvest)', 'value': harv_ptev, 'se': harv_ptev_se, 'unit': '%/yr'},
        {'component': 'Severity (natural)', 'value': nat_agbd, 'se': nat_agbd_se, 'unit': r'MgC ha$_\mathrm{D}^{-1}$'},
        {'component': 'Severity (harvest)', 'value': harv_agbd, 'se': harv_agbd_se, 'unit': r'MgC ha$_\mathrm{D}^{-1}$'},
        {'component': 'Relative severity (natural)', 'value': nat_rel_agbd, 'se': nat_rel_agbd_se, 'unit': '%'},
        {'component': 'Relative severity (harvest)', 'value': harv_rel_agbd, 'se': harv_rel_agbd_se, 'unit': '%'},
        {'component': 'Harvest total AGB loss', 'value': cc, 'se': se_cc, 'unit': 'MtC'},
        {'component': 'Natural total AGB loss', 'value': nat_flux, 'se': se_nat, 'unit': 'MtC'},
        {'component': 'Total AGB loss', 'value': total_flux, 'se': total_se, 'unit': 'MtC'},
    ])
    if year_start is not None and year_end is not None:
        def _b(agent, metric='disturbance_rate'):
            return level_basis(level_mode, agent, metric, year_start, year_end)
        both = f"harvest {_b('harvest')}; natural {_b('natural')}"
        table['basis'] = [
            _b('natural'), _b('harvest'),
            f"Sen slope {year_start}–{year_end}", f"Sen slope {year_start}–{year_end}",
            _b('natural', 'mean_patch_size'), _b('harvest', 'mean_patch_size'),
            f"Sen slope {year_start}–{year_end}", f"Sen slope {year_start}–{year_end}",
            'before/after AGB contrast', 'before/after AGB contrast',
            'before/after AGB contrast', 'before/after AGB contrast',
            f"{_b('harvest')} rate × severity", f"{_b('natural')} rate × severity",
            f"rates: {both}",
        ]
    table['pct_error'] = np.where(
        table['value'].abs() > 0,
        100.0 * table['se'] / table['value'].abs(),
        np.nan,
    )
    lo, hi = _clip_national_ci_bounds(table)
    table['ci_95_low'] = lo
    table['ci_95_high'] = hi
    table['ci_95'] = np.maximum(table['value'] - lo, hi - table['value'])
    return table


def print_national_uncertainty_table(table):
    """Print the national uncertainty budget."""
    print('\nNational uncertainty (TFV-block of the row-level errors; period-mean rates: '
          'national annual series)')
    print(f'ci_95: half-width of the 95% CI (± value; z = {NATIONAL_CI_Z_95:.2f}, clipped to physical bounds)')
    out = table[['component', 'value', 'ci_95', 'unit', 'pct_error']].copy()
    print(out.to_string(index=False, formatters={
        'value': lambda x: f'{x:10.3f}',
        'ci_95': lambda x: f'{x:10.3f}' if pd.notna(x) else '        n/a',
        'pct_error': lambda x: f'{x:8.1f}%' if pd.notna(x) else '     n/a',
    }))


def aggregate_regional_data(df, agent_type):
    """Aggregate disturbance rows to SER.

    Means use the TFV-block SE of the row errors. Relative trends are
    100 × mean(slope) / mean(2020 level). Lost biomass is the sum of the
    row fluxes, with the same TFV-block applied to the row flux errors.
    """
    if agent_type == 'natural':
        filtered_df = df.loc[df.agent == 'natural']
    elif agent_type == 'harvest':
        filtered_df = df.loc[df.agent == 'harvest']
    else:
        raise ValueError(f"agent_type must be 'natural' or 'harvest', got {agent_type!r}")

    fill_values = {
        'd_area_2020_perc': 0, 'd_area_2020_error_perc': 0,
        'slope_pp': 0, 'slope_pp_err': 0, 'd_area_level_slope_cov': 0,
        'mean_patch_size_2020': 0, 'mean_patch_size_2020_error': 0,
        'slope_patch_ha': 0, 'slope_patch_ha_err': 0, 'patch_level_slope_cov': 0,
        'disturbance_rate_2020_error': 0,
        AGBD_LOSS_ERROR_COLUMN: 0,
    }
    if RELATIVE_AGBD_LOSS_COLUMN in filtered_df.columns:
        fill_values[RELATIVE_AGBD_LOSS_COLUMN] = 0
    if RELATIVE_AGBD_LOSS_ERROR_COLUMN in filtered_df.columns:
        fill_values[RELATIVE_AGBD_LOSS_ERROR_COLUMN] = 0
    if RATE_X_SEVERITY_COLUMN in filtered_df.columns:
        fill_values[RATE_X_SEVERITY_COLUMN] = 0
    if RATE_X_SEVERITY_ERROR_COLUMN in filtered_df.columns:
        fill_values[RATE_X_SEVERITY_ERROR_COLUMN] = 0
    filtered_df = filtered_df.fillna(fill_values)
    if 'lost_agb' in filtered_df.columns:
        filtered_df = filtered_df.fillna({'lost_agb': 0, 'lost_agb_error': 0})

    def _mean_of(value_col, sigma_col):
        def _fn(x):
            if x['total_area'].sum() <= 0:
                return 0.0
            mean, _ = _mean_tfv(x, value_col, sigma_col)
            return 0.0 if not np.isfinite(mean) else mean
        return _fn

    def _se_of(value_col, sigma_col):
        def _fn(x):
            if x['total_area'].sum() <= 0:
                return 0.0
            _, se = _mean_tfv(x, value_col, sigma_col)
            return 0.0 if not np.isfinite(se) else se
        return _fn

    def _ratio_mean(value_col):
        spec = RATIO_OF_MEANS_SPECS[value_col]
        def _fn(x):
            if x['total_area'].sum() <= 0:
                return 0.0
            ratio, _ = ratio_of_means_stats(x, *spec)
            return 0.0 if not np.isfinite(ratio) else float(ratio)
        return _fn

    def _ratio_se(value_col):
        spec = RATIO_OF_MEANS_SPECS[value_col]
        def _fn(x):
            if x['total_area'].sum() <= 0:
                return 0.0
            _, se = ratio_of_means_stats(x, *spec)
            return 0.0 if not np.isfinite(se) else float(se)
        return _fn

    agg_dict = {
        'd_area_2020_perc': _mean_of('d_area_2020_perc', 'd_area_2020_error_perc'),
        'd_area_2020_error_perc': _se_of('d_area_2020_perc', 'd_area_2020_error_perc'),
        'd_area_evolution_perc': _ratio_mean('d_area_evolution_perc'),
        'd_area_evolution_error_perc': _ratio_se('d_area_evolution_perc'),
        'mean_patch_size_2020': _mean_of('mean_patch_size_2020', 'mean_patch_size_2020_error'),
        'mean_patch_size_2020_error': _se_of('mean_patch_size_2020', 'mean_patch_size_2020_error'),
        'mean_patch_size_evolution_perc': _ratio_mean('mean_patch_size_evolution_perc'),
        'mean_patch_size_evolution_error_perc': _ratio_se('mean_patch_size_evolution_perc'),
        AGBD_LOSS_COLUMN: _mean_of(AGBD_LOSS_COLUMN, AGBD_LOSS_ERROR_COLUMN),
        AGBD_LOSS_ERROR_COLUMN: _se_of(AGBD_LOSS_COLUMN, AGBD_LOSS_ERROR_COLUMN),
    }
    if RELATIVE_AGBD_LOSS_COLUMN in filtered_df.columns:
        agg_dict[RELATIVE_AGBD_LOSS_COLUMN] = _mean_of(
            RELATIVE_AGBD_LOSS_COLUMN, RELATIVE_AGBD_LOSS_ERROR_COLUMN,
        )
    if RELATIVE_AGBD_LOSS_ERROR_COLUMN in filtered_df.columns:
        agg_dict[RELATIVE_AGBD_LOSS_ERROR_COLUMN] = _se_of(
            RELATIVE_AGBD_LOSS_COLUMN, RELATIVE_AGBD_LOSS_ERROR_COLUMN,
        )
    if RATE_X_SEVERITY_COLUMN in filtered_df.columns:
        agg_dict[RATE_X_SEVERITY_COLUMN] = _mean_of(
            RATE_X_SEVERITY_COLUMN, RATE_X_SEVERITY_ERROR_COLUMN,
        )
    if RATE_X_SEVERITY_ERROR_COLUMN in filtered_df.columns:
        agg_dict[RATE_X_SEVERITY_ERROR_COLUMN] = _se_of(
            RATE_X_SEVERITY_COLUMN, RATE_X_SEVERITY_ERROR_COLUMN,
        )
    if MEAN_HARVEST_AGE_COLUMN in filtered_df.columns:
        def _rot_mean(x):
            work = _harvest_age_mean_subset(x)
            if work.empty or work['total_area'].sum() <= 0:
                return np.nan
            return float(np.average(work[MEAN_HARVEST_AGE_COLUMN], weights=work['total_area']))
        agg_dict[MEAN_HARVEST_AGE_COLUMN] = _rot_mean
    if MEAN_HARVEST_AGE_ERROR_COLUMN in filtered_df.columns:
        def _rot_se(x):
            work = _harvest_age_positive_subset(x)
            if work.empty or work['total_area'].sum() <= 0:
                return 0.0
            se = stderr_area_weighted_mean_tfv_block(work, MEAN_HARVEST_AGE_ERROR_COLUMN)
            return 0.0 if not np.isfinite(se) else float(se)
        agg_dict[MEAN_HARVEST_AGE_ERROR_COLUMN] = _rot_se
    if 'lost_agb' in filtered_df.columns:
        agg_dict['lost_agb'] = lambda x: float(np.sum(x['lost_agb']))
        agg_dict['lost_agb_error'] = lambda x: se_lost_agb_national(x)

    agg_df = (filtered_df.groupby('ser', group_keys=False)
              .apply(lambda x: pd.Series({k: v(x) for k, v in agg_dict.items()}), include_groups=False)
              .reset_index())
    for col in ('d_area_2020_perc', 'd_area_2020_error_perc', AGBD_LOSS_COLUMN,
                AGBD_LOSS_ERROR_COLUMN, RATE_X_SEVERITY_COLUMN, RATE_X_SEVERITY_ERROR_COLUMN):
        if col in agg_df.columns:
            agg_df[col] = agg_df[col].clip(lower=0.0)
    _clip_relative_agbd_pct(agg_df)
    return agg_df


def calculate_weighted_stats(group, column, sigma_col=None):
    """Area-weighted mean and pooled SE only; requires an explicit sigma column."""
    if column in RATIO_OF_MEANS_SPECS:
        return calculate_weighted_stats_national(group, column)
    sigma_col = sigma_col or _sigma_col_for_value(column)
    if sigma_col is None or sigma_col not in group.columns:
        raise KeyError(f"Missing sigma column '{sigma_col}' for '{column}'")
    return calculate_weighted_stats_national(group, column, sigma_col)


def _area_weighted_mean_se(group, value_col, sigma_col):
    """Area-weighted mean and TFV-block SE of the row-level errors."""
    return _mean_tfv(group, value_col, sigma_col)


def calculate_weighted_stats_national(group, value_col, sigma_col=None):
    """Area-weighted mean and TFV-block SE of the row-level values.

    Relative trends are 100 × mean(slope) / mean(2020 level), formed on this group.
    """
    if value_col in RATIO_OF_MEANS_SPECS:
        ratio, se = ratio_of_means_stats(group, *RATIO_OF_MEANS_SPECS[value_col])
        return pd.Series({'mean': ratio, 'std': se})
    if sigma_col is None:
        sigma_col = _sigma_col_for_value(value_col)
    mean, se = _area_weighted_mean_se(group, value_col, sigma_col)
    return pd.Series({'mean': mean, 'std': se})


def calculate_sum_stats(group, column, error_column=None, flux_kind=None):
    """Sum of lost biomass (MtC) and the TFV-block SE of the row flux errors."""
    sum_val = np.sum(group[column])
    if column == 'lost_agb':
        err_val = se_lost_agb_national(group)
    else:
        err_val = np.nan
    return pd.Series({'mean': sum_val, 'std': err_val})
