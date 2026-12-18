"""National annual disturbed-area series, the SE of its period mean and a block-permutation
test of its Sen slope.

Used by 05 (trend tests on the national series, and the check of series with too few
disturbed years for a trend test) and 08 (national SE of a period-mean
rate). For episodic disturbance (storm, drought, bark-beetle years hit every stratum at
once), the SE of the national period-mean rate is taken from the national series itself,
SD / √n_eff, instead of combining cell SEs: the series carries the spatial correlation
of the shock years without a model for it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lib.config import excluded_tfv_set
from lib.trends.mann_kendall import sen_slope_xy
from lib.trends.pipeline import prepare_patches


def national_annual_series(cfg: dict, year_start: int, year_end: int) -> pd.DataFrame:
    """Disturbed area (Mha) per year (rows) and agent (columns), quiet years as 0."""
    raw = pd.read_parquet(Path(cfg["patches_parquet"]).expanduser())
    df = prepare_patches(raw, excluded_tfv_set(cfg))
    series = df.groupby(["agent", "year"])["area"].sum().unstack(0).sort_index()
    return series.reindex(range(int(year_start), int(year_end) + 1), fill_value=0.0).fillna(0.0)


def period_mean_relative_se(y) -> dict:
    """Relative SE of the mean of an annual series, SD / (√n_eff · mean).

    n_eff = n (1 − r₁) / (1 + r₁) for a positive lag-1 autocorrelation r₁ (AR(1)
    variance inflation), else n (a negative r₁ is not used to shrink the SE).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    mean = float(y.mean()) if n else np.nan
    if n < 3 or not mean > 0:
        return {"n_years": n, "mean": mean, "sd": np.nan, "lag1": np.nan,
                "n_eff": np.nan, "rel_se": np.nan}
    sd = float(y.std(ddof=1))
    r1 = float(np.corrcoef(y[:-1], y[1:])[0, 1]) if sd > 0 else 0.0
    n_eff = n * (1.0 - r1) / (1.0 + r1) if r1 > 0 else float(n)
    n_eff = max(n_eff, 2.0)
    return {"n_years": n, "mean": mean, "sd": sd, "lag1": r1, "n_eff": n_eff,
            "rel_se": sd / (np.sqrt(n_eff) * mean)}


def national_period_se(cfg: dict) -> pd.DataFrame:
    """One row per agent: series mean (kha/yr), SD, lag-1, n_eff and relative SE."""
    ys, ye = int(cfg["year_start"]), int(cfg["year_end"])
    series = national_annual_series(cfg, ys, ye)
    rows = []
    for agent in series.columns:
        st = period_mean_relative_se(series[agent].to_numpy() * 1e3)  # Mha → kha
        rows.append({"agent": agent, "year_start": ys, "year_end": ye,
                     "mean_kha_per_yr": st.pop("mean"), "sd_kha_per_yr": st.pop("sd"), **st})
    return pd.DataFrame(rows)


BLOCK_YEARS = 5  # block length of the permutation test (see block_permutation_sen)


def block_permutation_sen(x, y, *, block: int = BLOCK_YEARS, n_perm: int = 2000, seed: int = 0) -> dict:
    """Block-permutation test of the Sen slope of an annual series (two-sided).

    Under "no trend" the series is cut into blocks of ``block`` consecutive years (block
    boundaries shifted at random by a circular rotation) and the blocks are shuffled without
    replacement; p is the share of shuffles with |Sen slope| >= the observed one. Serial
    dependence within a block is kept. In simulations with n = 26, the false-positive rate
    at p < 0.05 is 5 % for white noise with 1–5-year blocks and, for AR(1) noise with
    r = 0.5, 10 % with 3-year and 7 % with 5-year blocks: hence 5 by default. Residuals
    around the fitted line are not resampled: their spread is too narrow (overconfident).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(y)
    slope, _ = sen_slope_xy(x, y)
    block = int(min(max(block, 1), n))
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_perm):
        rot = np.roll(y, -int(rng.integers(0, n)))
        chunks = [rot[i:i + block] for i in range(0, n, block)]
        r = np.concatenate([chunks[j] for j in rng.permutation(len(chunks))])
        hits += abs(sen_slope_xy(x, r)[0]) >= abs(slope)
    return {"sen_slope": float(slope), "block_years": block, "n_perm": int(n_perm),
            "p_block_permutation": float((1.0 + hits) / (n_perm + 1.0))}


THIN_KEYS = ["TFV", "ser", "agent"]


def stratum_annual_areas(cfg: dict, year_start: int, year_end: int) -> pd.DataFrame:
    """Disturbed area (Mha) per stratum (TFV × SER × agent, rows) and year (columns), quiet years as 0."""
    raw = pd.read_parquet(Path(cfg["patches_parquet"]).expanduser())
    df = prepare_patches(raw, excluded_tfv_set(cfg))
    table = df.groupby([*THIN_KEYS, "year"])["area"].sum().unstack("year")
    years = range(int(year_start), int(year_end) + 1)
    return table.reindex(columns=years).fillna(0.0)


def thin_series_sensitivity(
    trends: pd.DataFrame,
    annual: pd.DataFrame,
    *,
    min_years: int,
    windows: dict[str, tuple[int, int]],
    onset_year: int,
    level_year: int = 2020,
) -> pd.DataFrame:
    """Effect on the national 2020 rate and trend of series with 1 … min_years − 1 disturbed years.

    Such series get their period mean as 2020 level and no trend test, so a disturbance
    regime that starts late (zeros early, disturbances in recent years only) is flattened.
    For each agent the thin series' level is replaced by (a) the mean rate over each
    window in ``windows`` ("<name>"), (b) the larger of that and the published level
    ("<name>_upper", an upper bound for a recent onset), and (c) their Theil–Sen line at
    ``level_year`` ("sen_line"; for mostly-zero series both slope and median are 0, so this
    drops them). The national rate is the forest-area-weighted mean of the
    published ``disturbance_rate_2020``, as in 08. ``trend_ols_pct_per_yr`` adds the
    thin series' least-squares slopes (Theil–Sen is 0 for them: most year pairs are 0 – 0)
    to the national relative trend, in % of the national 2020 rate per year;
    ``trend_ols_pos_pct_per_yr`` keeps rising series only.

    ``trends``: SER-level rows (``gap_filled`` 0) with TFV, ser, agent, total_area and
    disturbance_rate_2020. ``annual``: ``stratum_annual_areas`` output (Mha).
    """
    t = trends.loc[pd.to_numeric(trends.get("gap_filled", 0), errors="coerce").fillna(0).eq(0)].copy()
    t["TFV"] = t["TFV"].astype(str)
    a = annual.copy()
    a.index = a.index.set_levels(a.index.levels[0].astype(str), level=0)
    years = np.asarray(a.columns, dtype=float)
    area = a.reindex(pd.MultiIndex.from_frame(t[THIN_KEYS])).fillna(0.0).to_numpy()
    w = pd.to_numeric(t["total_area"], errors="coerce").fillna(0.0).to_numpy()
    rate = np.divide(area, w[:, None], out=np.zeros_like(area), where=w[:, None] > 0)
    level = pd.to_numeric(t["disturbance_rate_2020"], errors="coerce").fillna(0.0).to_numpy()

    n_pos = (area > 0).sum(axis=1)
    first = np.where(n_pos > 0, years[np.argmax(area > 0, axis=1)], np.nan)
    total = rate.sum(axis=1)
    late = np.divide(rate[:, years >= onset_year].sum(axis=1), total,
                     out=np.zeros_like(total), where=total > 0)
    xc = years - years.mean()
    ols = (rate - rate.mean(axis=1, keepdims=True)) @ xc / float(xc @ xc)

    alternatives: dict[str, np.ndarray] = {}
    for name, (ys, ye) in windows.items():
        m = rate[:, (years >= ys) & (years <= ye)].mean(axis=1)
        alternatives[name] = m
        alternatives[f"{name}_upper"] = np.maximum(m, level)
    sen = np.zeros(len(t))
    for i in np.flatnonzero(n_pos > 0):
        b, c = sen_slope_xy(years, rate[i])
        sen[i] = max(c + b * level_year, 0.0) if np.isfinite(b) else level[i]
    alternatives["sen_line"] = sen

    rows = []
    agents = t["agent"].to_numpy()
    for agent in pd.unique(agents):
        g = agents == agent
        thin = g & (n_pos > 0) & (n_pos < min_years)
        W = w[g].sum()
        nat = float(np.sum(w[g] * level[g]) / W)
        base = {
            "agent": agent, "min_years_ser": min_years,
            "n_series": int(g.sum()), "n_thin": int(thin.sum()),
            "thin_forest_area_pct": 100.0 * w[thin].sum() / W,
            "thin_disturbance_share_pct": 100.0 * np.sum(w[thin] * level[thin]) / (nat * W),
            "n_thin_first_after_onset": int(np.sum(thin & (first >= onset_year))),
            "n_thin_half_after_onset": int(np.sum(thin & (late >= 0.5))),
            "thin_half_after_onset_area_pct": 100.0 * w[thin & (late >= 0.5)].sum() / W,
            "rate_2020_pct": 100.0 * nat,
            "trend_ols_pct_per_yr": 100.0 * np.sum(w[thin] * ols[thin]) / (nat * W),
            "trend_ols_pos_pct_per_yr": 100.0 * np.sum(w[thin] * np.clip(ols[thin], 0, None)) / (nat * W),
        }
        for name, alt in alternatives.items():
            lv = level.copy()
            lv[thin] = alt[thin]
            nat_alt = float(np.sum(w[g] * lv[g]) / W)
            rows.append({**base, "alternative": name, "rate_2020_alt_pct": 100.0 * nat_alt,
                         "change_pct": 100.0 * (nat_alt / nat - 1.0)})
    return pd.DataFrame(rows)
