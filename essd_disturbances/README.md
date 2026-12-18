# ESSD disturbances

Disturbance **rates**, **mean fragment sizes** and **disturbance severity** for France at species category (TFV) × small ecological region (SER) × agent. Trends use Mann–Kendall / Theil–Sen on annual patch stats; severity uses a space-for-time AGB quantile contrast. Figures (Fig. 4–5, SI7–SI11, SI14) are written by `08_make_figures.py`.

## Terms

| Name | Meaning |
|------|---------|
| **SER** | Sylvo-écorégion (`ser` / `grid`) |
| **GRECO** | Ecological region (`ser // 100` → letter A–K) |
| **TFV** | Forest-type / species-category code |
| **agent** | `natural` (stack codes 1+2) or `harvest` (3) |
| **disturbance_rate** | Disturbed area / forest area (annual fraction) |
| **gap_filled** | `0` SER · `1` GRECO · `2` national |
| **total_area** | SER×TFV forest mask area (Mha); **kept** when copying GRECO/national fits onto leftover SERs |

## Pipeline

```text
agent_multilayer + TFV + ser_shapefile + rasters.agb
        │
        ▼
00_materialize_latest_year.py  →  latest_disturbance_year_le2024_30m.tif
                                    latest_disturbance_agent_le2024_30m.tif
        │
        ├─► 01_build_patches.py     →  disturbance_patches.parquet
        │   01b_build_forest_area.py →  forest_tfv_ser_area.parquet
        │                                    │
        │                                    ▼
        │                              02_fit_trends.py  →  disturbance_trends.csv
        │
        └─► 03_build_agb_stats.py   →  disturbance_agb_stats.parquet
                                             │
                                             ▼
                                       04_compute_severity.py  →  disturbance_severity.csv
                                             │
                                             ▼
                                             │
        (essd_harvest_age: mean harvest age, needs 00–04)
                                             │
  05_trend_sensitivity.py     → trend_sensitivity.csv, national_series_trends.csv, trend_sensitivity_thin_series.csv   (optional)
  06_severity_sensitivity.py  → severity_sensitivity.csv                            (optional)
  07_compute_variance.py      → η² CSVs
  08_make_figures.py          → PNGs (+ joined figure CSV, national table)
# or: run_all.py  (whole chain; 05–06 with --with-sensitivity)
```

```bash
cd essd_disturbances
python3 -m pip install -r requirements.txt
cp config.example.yaml config.yaml   # edit paths

python3 00_materialize_latest_year.py   # once (--force to rebuild year+agent)
python3 01_build_patches.py --workers 8   # --all-variants: + majority and ΔNBR 0.10/0.27/0.44, one pass
python3 01b_build_forest_area.py   # TFV mask × SER census (or built on demand by 02)
python3 02_fit_trends.py
python3 03_build_agb_stats.py --workers 8   # from the pixel cache shared with 06 (--no-cache: direct)
python3 04_compute_severity.py
python3 05_trend_sensitivity.py     # min_years 8/10/12, start 1999/2000/2001, window 2000–2022, level modes,
                                    # + direct tests of the national annual series (--series-only)
python3 06_severity_sensitivity.py --workers 8   # windows, clean filter, statistic, ΔNBR (both cohorts)
python3 06_severity_sensitivity.py --clean-years --dnbr 0.10 0.27 0.44 --out severity_sensitivity_dnbr.csv   # ΔNBR only
python3 07_compute_variance.py      # one-way + two-way η² (after essd_harvest_age for harvest age)
python3 08_make_figures.py          # joins trends+severity; writes PNGs
# patch sensitivity: 01_build_patches.py --patch-tfv-mode majority (or --all-variants)
# ΔNBR sensitivity: 01_build_patches.py --min-dnbr 0.10 (or --all-variants) writes disturbance_patches_dnbrNN.parquet;
#   the latest-event filter drops a pixel whose latest disturbance has ΔNBR below the threshold (or no ΔNBR).
#   Earlier events of a pixel have no ΔNBR on the TFV grid and stay unfiltered. 05 reads these files (--dnbr).
#   then 02_fit_trends.py --patches …/disturbance_patches_majority.parquet --trends-out disturbance_trends_majority.csv
python3 tests/test_levels.py        # unit tests (also test_severity, test_trends, test_agent_stack, test_national, test_annual_series)
# or: python3 run_all.py --workers 8 [--with-sensitivity] [--skip-build] [--start-at 07] [--stop-after 04]
# smoke: --max-polygons 2
# CSV only: python3 08_make_figures.py --prepare-only
```

Run scripts from this directory (they import `lib/`). Python ≥ 3.10.

## Config

See `config.example.yaml`.

- **SER polygons:** `ser_shapefile` only (`France_ser.shp`); `codeser` like `A11` → numeric id `111`. No SER raster.
- **Agent stack:** `rasters.agent_multilayer`, `agent_first_year` (band 1), `agent_last_year`, `agent_nodata` (255).
- **Latest maps:** written by `00` (or pin with `rasters.disturbance_year` / `rasters.disturbance_agent`). Required by `03`.
- **Trend years:** `year_start`–`year_end` inclusive (defaults `1999`–`2024`). Figures report **2020** levels from the fitted line (or median when the MK trend is not kept).
- **Severity windows** are inclusive: `before_range` (default `2021-2024`) = pre-disturbance cohort; `after_range` (default `2016-2019`) = post-disturbance cohort. The design needs the AGB map to date from between the two windows (after the after-window disturbances, before the before-window ones). `AGB_Martin` is a **2020** AGB map (not in the GeoTIFF metadata), so the default windows meet this: 2016–2019 events are 1–4 years before the map, 2021–2024 events 1–4 years after it.
- **Before-cohort clean filter:** `before_clean_years` (default 20), `previous_min_gap` (default 2).
- **Severity SE:** `severity_tile_km` (10), `severity_n_boot` (200), `severity_boot_max_pixels`, `seed`.
- **Trend tests:** `mk_test` (`hamed_rao` default, or `original`), `trend_fdr` (0.05; null to switch off).
- **2020 level:** `level_mode` per agent (default harvest = `sen_line`, natural = `period_mean`; also `significant_line` = v2.0.0 rule).
- **Patches:** `patch_tfv_mode` (`split` default, or `majority`).
- **SI11 Kowalski:** optional `kowalski_loss_csv` + `kowalski_grid_shp` (Planet 10 km Europe grid, clipped to France).
- Default TFV exclusions: `0`, `400`, `forest`, `504`, `506`.

## Method

**00 latest year + agent:** one block-wise pass over the agent stack → three co-registered DEFLATE GeoTIFFs (newest→oldest per tile; years `agent_first_year`…`agent_last_year` inclusive): year (`uint16`), agent at that year (`uint8`), and the **previous** (second most recent) disturbance year (`uint16`, 0 = none; used by the before-cohort filter in 03). Same approach as `essd_growth_curves`.

**01 patches:** per SER × year × TFV × agent — pixel count, patch count, mean/std patch size (8-connect). Fire (2) collapsed into natural (1). Still reads the multilayer stack (needs every year). With `patch_tfv_mode: majority`, patches are labelled per agent only and each patch is assigned its majority TFV (ties → lower code), so a clear-cut across a TFV boundary is one patch; pixel counts (rates) are unchanged. Patches are still cut at SER boundaries in both modes. Each (TFV, agent) group is labelled inside its own bounding box only (same components, about 4× faster). `--all-variants` reads the rasters once per SER and writes the published file, `*_majority` and the ΔNBR files (`*_dnbr10`, `*_dnbr27`, `*_dnbr44`), which differ only in the pixel mask and the labelling.

**01b forest area:** census of every SER×TFV with pixels on the TFV mask (independent of disturbance). Used as the trends universe so never-disturbed forest gets structural-zero rows.

**02 trends:** Quiet years (no patches) are filled as `disturbance_rate=0` / `patch_count=0` over `year_start`–`year_end` (patch sizes stay NaN). When the Mann–Kendall trend is not kept, the 2020 level is: **rate = mean** over the 26 zero-filled years, SE `σ/√N × c(N)` (`mean_std_*`; same finite-sample `c(N)` as severity); **patch size = median** over years with patches (quiet years excluded), SE `1.253 σ/√N × c(N)` (`median_std_*`). The trend test is the **Hamed–Rao modified Mann–Kendall** (`mk_test: hamed_rao`; variance of S corrected for autocorrelation from storm/drought pulses; a degenerate variance gives `no trend`). After fitting, **Benjamini–Hochberg** is applied per metric × agent across SER cells with `n_years_positive ≥ min_years_ser` (`trend_fdr`, default 0.05): trends with `qvalue_<metric> ≥ 0.05` become `no trend`, so their 2020 level falls back to the mean/median. **2020 level (`level_mode`, per agent).** Published: **harvest = `sen_line`, natural = `period_mean`**. Harvest has a significant national trend and disturbance almost every year, so the Sen line and the mean barely differ. For episodic disturbance with no significant trend (natural: storms, drought, bark beetle), the expected annual rate is best estimated by the period mean; the Sen line passes through the median year and leaves out the peaks. With `period_mean`, every series takes the period level (mean rate, median patch size; `slope_type = period`), and its slope is reported only where the trend is significant (labelling). The Sen-line value is always written as `<metric>_2020_line` (+ `_error`) as a sensitivity. With `sen_line`, every series with a trend fit (≥ `min_years_ser` disturbed years) gets its 2020 level from the Sen line, whether or not the trend is significant; significance (after FDR) only labels the trend. This removes the jump at p = 0.05, and the test / FDR choice no longer moves levels; the aggregated relative trends use the same Sen slopes as the levels. With `significant_line` (v2.0.0), only significant lines are used and other series take the period level. A line whose 2020 value is below the floor (negative rate, < 1 pixel) falls back to the period level and is flagged `floored`. `slope_type_<metric>`: `significant`, `nonsignificant` (sen_line), `zero` (significant_line), `period` (period_mean), `floored`, `null` (1 .. min_years−1 years), `none`. The period summaries are published separately as `<metric>_period` (+ `_error`): mean rate and median patch size over `year_start`–`year_end`, not referenced to 2020. The **2020 level SE** of a kept line includes the intercept–slope covariance: `Var = σ_a² + dt²σ_b² − 2·dt·x̄·σ_b²` with dt = 2020 − `year_start` and x̄ the mean fitted year (`x_mean_<metric>`); the level–slope covariance is `(dt − x̄)σ_b²` (`lib/levels.py`). GRECO/national fits use the census forest area of every SER in the level as the denominator. Mann–Kendall + Theil–Sen are kept only when `n_years_positive ≥ min_years_ser` (default 10); thinner series get `trend_* = no trend` and a null slope. The Theil–Sen slope and Kendall–Theil intercept are computed on calendar years (`sen_slope_xy` in `lib/trends/mann_kendall.py`), not on the position in the series, so the years missing from patch-size series (no patches) are handled correctly; the Mann–Kendall test itself only uses the order of the values. Cascade **SER → GRECO → national** with `gap_filled` 0/1/2 uses **all** SERs at the donor level. In practice, every SER key with at least one disturbed year is fitted at SER level, so trends all have `gap_filled = 0`. Gap-fill copies trend/mean statistics but **restores SER×TFV `total_area` from the mask census**. Mask forest with **no** observed disturbance (either agent) gets **structural zeros** (`mean=0`, SE=0, `n_years_positive=0`). Independent of severity.

**03 AGB stats:** for each configured year window, sample `rasters.agb` on pixels whose **latest** disturbance year (from `00`) falls in that window, using the co-registered latest-agent map; write quantiles + `count` and `year_range`. For the **before** window only, pixels with `AGB == 0` are excluded, and so are pixels whose previous disturbance (from `00`) is within `before_clean_years` of the window start and at least `previous_min_gap` years before their latest one (not regrown, so not a pre-disturbance reference; dropped pixels counted in `n_dropped_prev`). Each group also gets a **spatial block bootstrap** (`severity_n_boot` resamples of `severity_tile_km` square tiles, L93): `boot_se_q50` (median), `boot_se_mid` (½(q05 + q50)), `boot_se_mean`, `boot_se_mid_mean` (½(q05 + mean)) and `n_tiles`. With `severity_min_dnbr` set (sensitivity only), pixels of both windows whose latest event has ΔNBR below the threshold are dropped and counted in `n_dropped_dnbr`. The ΔNBR comes from `latest_dnbr_le<Y>_30m.tif`, which `00` builds from the EFDA severity stack (`rasters.dnbr_stack`, one band per year, ΔNBR × 1000, positive = loss) each pixel takes the band of its latest disturbance year. Use the stack warped onto the TFV grid **together with the agent stack** (`essd_growth_curves/00a_warp_efda_v30.sh`, same `gdalwarp` nearest call), so the pixels match one to one and the stack is read directly. A stack in another CRS is still accepted (nearest-neighbour WarpedVRT), but its pixels do not match the agent stack's warp exactly: on the 2024 build, 1.38 % of disturbed pixels then got no ΔNBR, against 0.00 % with the co-warped stack (and the warp takes about 2 h). `00` prints the share of disturbed pixels that get a ΔNBR, and rebuilds the raster when `rasters.dnbr_stack` changes (its path is stored in the GeoTIFF tags). **Pixel cache:** by default 03 does not read the rasters directly: the disturbed pixels of each SER (TFV, agent, AGB, latest and previous year, ΔNBR, tile) for every year of the 06 windows go once to `sens_pixel_cache/`, and 03 and each 06 variant are computed from it with the same rules and bootstrap random order (checked identical to the direct build). `_manifest.json` records the input files (size, modification time), years and polygons; the cache is wiped and rebuilt when any of them changes, and an interrupted build resumes.

**04 severity:** **disturbance severity** = space-for-time AGB stock loss per disturbed hectare (regrowth-adjusted mean difference; Mg ha⁻¹ biomass here, MgC ha_D⁻¹ in the figures). It is a stock loss, not an emission, and not a loss "one year after" the event. Columns keep the historical names `agb_lost` / `*_conservative`.  
`agb_lost = max(0, before − after)` with three statistics, all written as `agb_lost_<stat>` (+ `_error`, `relative_*`); `severity_stat` picks the one copied to `agb_lost`:  
`mean_q05` (default): `mean_before − ½(q05_after + mean_after)`; `median_q05` (v2.0.0): `q50_before − ½(q05_after + q50_after)`; `mean`: `mean_before − mean_after`.  
Totals (rate × severity × area) are sums, so they need a mean, not a median; the ½(q05 + ·) term bounds the regrowth of the 1–4-year-old after cohort (`mean` is the version without it). The SE combines the block-bootstrap SEs of the before statistic and the after statistic (analytic factors under normality: median π/2, ½(q05+q50) 1.813, mean 1, ½(q05+mean) 1.866, × σ²/n); groups with fewer than 5 tiles use the i.i.d. formula × the median design effect of their agent. GRECO/national fills average SER statistics with SE `√Σse² / k`. AGB-map error is not included (`INCLUDE_AGB_MAP_ERROR` in the figures adds it on request). Relative loss = `100 × agb_lost / before` (the before statistic of the version) when it is > 0. SER usable only if both windows exist; GRECO/national fills use **all** SERs at that level. Same `gap_filled` codes. After the AGB-stats universe is filled, any TFV×SER×agent that has a **disturbance rate** (trends) but still no severity is gap-filled the same way (GRECO → national) for both harvest and natural.

**08 figures:** join trends + severity; convert absolute severity to **MgC ha⁻¹** with carbon fraction **0.475**. National / SER / forest-type / TFV aggregates are weighted means with TFV-block SEs: **severity** (absolute and relative) is weighted by **disturbed area in 2020** (rate × forest area), **mean fragment size** (column `mean_patch_size`: mean size of 8-connected disturbed fragments within one SER × TFV × agent stratum) by **patch count in 2020** (so the mean is Σ disturbed area / Σ fragments), everything else (rates, rate × severity) by forest area; relative trends are `100 × mean(slope) / mean(2020 level)`. Map titles and the `basis` column of `disturbance_national_uncertainty.csv` say what each level is (`lib.levels.level_basis`): harvest **2020, Sen line** (a trend-based estimate, not an observation), natural **1999–2024 mean** rate / **median** fragment size; AGB-loss intensity and total loss carry the basis of their rate.

**National uncertainty.** Cell SEs are combined with the TFV-block rule (correlated within a TFV, independent across TFVs). For agents whose 2020 level is the **period mean** (natural), the national rate SE is instead taken from the **national annual series**: SD / √n_eff of the 1999–2024 disturbed area (n_eff = n(1 − r₁)/(1 + r₁) for a positive lag-1 autocorrelation r₁; `lib/trends/national.py`, written to `disturbance_national_series_se.csv`). Storm, drought and bark-beetle years hit every stratum at once, which the TFV-block rule would treat as independent across TFVs; the series carries that correlation directly. The national natural total-loss SE is then `√[(total × rel. SE of the rate)² + (TFV-block SE of the severity part)²]`. The **rate–severity covariance is not propagated**: both depend on EFDA detection, but missing or adding low-severity events moves them in opposite directions (restricting to ΔNBR ≥ 0.27 halves the event count but raises severity by only 7–9 % (harvest 58.6 → 64.1, natural 55.2 → 58.9 MgC ha_D⁻¹), `severity_sensitivity_dnbr.csv`), so the covariance is negative and leaving it out makes the total-loss SE conservative. SI TFV order uses disturbance `total_area`. SI11 compares rate-weighted harvest+natural severity to Kowalski SER means (`ours − Kowalski`).

## Outputs

| File | Content |
|------|---------|
| `latest_disturbance_year_le2024_30m.tif` | Latest disturbance year map |
| `latest_disturbance_agent_le2024_30m.tif` | Agent at that latest year (1/2/3) |
| `previous_disturbance_year_le2024_30m.tif` | Second most recent disturbance year (0 = none) |
| `severity_sensitivity.csv` | National severity per window pair × `before_clean_years` × ΔNBR threshold × `severity_stat` (06) |
| `severity_sensitivity_shift_by_stratum.csv` | Per stratum (agent × TFV × SER, observed only) and variant: mean AGB before, after, their shift (before − after) and the published mean_q05 severity (06). The window variants include those centred on 2020 (k = 1, 2, 3 years, 2020 left out: 2021–2021/2019–2019, 2021–2022/2018–2019, 2021–2023/2017–2019) |
| `severity_sensitivity_dnbr.csv` (+ `_shift_by_stratum`) | ΔNBR rows only (published windows and clean filter; 06 `--clean-years --dnbr 0.10 0.27 0.44 --out severity_sensitivity_dnbr.csv`) |
| `trend_sensitivity.csv` | National 2020 rate, relative trend, significant count / area share (after FDR) per `min_years_ser` × window (`year_start`–`year_end`, incl. 2000–2022) × BH FDR level `trend_fdr` (0.01, 0.05 reference, 0.1) × ΔNBR threshold `min_dnbr` (blank = unfiltered; 0.10, 0.27, 0.44) × `level_mode` (published per-agent rule and each single mode). The ΔNBR filter only drops a pixel's *latest* event (earlier events have no ΔNBR on the grid), and recent events are more often the latest, so the filtered **trends** are biased downward by construction; use the ΔNBR rows for the 2020 levels only. With the difference from the reference (unfiltered, FDR 0.05, published window) in the national rate (`diff_rate_2020_pct_vs_ref`) and trend (`diff_trend_pct_vs_ref`) (05) |
| `trend_sensitivity_by_stratum.csv` | Per stratum (TFV × SER × agent) and variant (window, `min_years_ser`, `trend_fdr`, `min_dnbr`): published 2020 rate, its difference from the reference, the trend label and whether it changed from the reference (`trend_changed`) (05) |
| `national_series_trends.csv` | National annual disturbed-area series per agent and window (start 1999/2000/2001 to 2024, and 2000–2022): Sen slope, Hamed–Rao and classic MK p-values, and **block-permutation** p-values (3- and 5-year blocks shuffled under no trend; longer blocks allow more serial dependence but lose power; `block_permutation_sen` in `lib/trends/national.py`, ~5 % false positives on white noise, 7 % on AR(1) r = 0.5 in simulation) (05) |
| `trend_sensitivity_thin_series.csv` | Series with 1 … `min_years_ser` − 1 disturbed years (period-mean level, no trend test): counts, forest-area and disturbance shares, how many start late (≥ half of their disturbance from 2015), and the national 2020 rate when their level is replaced by the mean of 2016–2024 or 2018–2022, by the larger of that and the period mean (upper bound), or by their Sen line (0 for these mostly-zero series, so equivalent to dropping them); `trend_ols_*` adds their least-squares slopes to the national trend (`thin_series_sensitivity` in `lib/trends/national.py`) (05) |
| `disturbance_patches.parquet` | Annual patch stats (input to trends) |
| `disturbance_patches_majority.parquet`, `disturbance_patches_dnbr{10,27,44}.parquet` | Same with majority-TFV patches, and with the latest-event ΔNBR filter (01 `--all-variants`; inputs to 05 and to `disturbance_trends_majority.csv`) |
| `latest_dnbr_le2024_30m.tif` | ΔNBR × 1000 of each pixel's latest event (00, from `rasters.dnbr_stack`) |
| `sens_pixel_cache/` | Per-SER disturbed pixels for 03 and 06, with `_manifest.json` (inputs, years, polygons) |
| `forest_tfv_ser_area.parquet` | TFV mask × SER census (`n_pixels`, `total_area`) |
| `disturbance_agb_stats.parquet` | Before/after AGB quantiles (input to severity) |
| `disturbance_trends.csv` | Mann–Kendall + means + `gap_filled` + `total_area`, plus the published 2020 levels (`disturbance_rate_2020`, `mean_patch_size_2020` in ha, their `_2020_error`) and `slope_type_*`, all from `lib/levels.py` |
| `disturbance_severity.csv` | `agb_lost` / `relative_agb_lost` (+ errors) + `gap_filled` |
| `disturbance_trends_for_figures.csv` | Joined trends+severity for figures (no mean harvest age) |
| `disturbance_national_uncertainty.csv` | National 2020 values (rate, rate trend, mean fragment size, fragment-size trend, severity, total AGB loss) with SE and 95 % CI (TFV-block errors; period-mean rates from the national series), written by `08` |
| `disturbance_national_series_se.csv` | National annual series per agent: mean, SD, lag-1, n_eff, relative SE of the period mean (08) |
| `disturbance_eta2_variance.csv` | One-way η² (SER / TFV / agent) + MC CI + permutation p |

**05 PNGs** (`figure_dir`, default `Resultat_France/Figures/ESSD`):

| File | Paper |
|------|--------|
| `Figure_4_disturbance_rate_and_patch_size.png` | Fig. 4 — rates, rate trends, mean fragment size, fragment-size trends |
| `Figure_5_disturbance_severity_and_agb_lost.png` | Fig. 5 — absolute/relative severity, rate×severity, total AGB loss |
| `Figure_SI7_relative_uncertainty_disturbance_rate.png` | Fig. SI7 |
| `Figure_SI8_disturbance_rate_by_species_category.png` | Fig. SI8 |
| `Figure_SI9_relative_uncertainty_severity_and_agb_lost.png` | Fig. SI9 |
| `Figure_SI10_disturbance_severity_by_species_category.png` | Fig. SI10 |
| `Figure_SI11_kowalski_severity_planet_10km.png` | Fig. SI11 — Kowalski SER abs/rel + ours−Kowalski diffs |
| `Figure_SI14_annual_series_examples.png` | Fig. SI14 — raw annual rate and mean fragment size for 4 example SER strata (`EXAMPLE_STRATA` in `lib/figures/fig_annual_series.py`) with the Sen line, period level ± 1σ and published 2020 level; series in `disturbance_example_annual_series.csv` |

## Layout

```text
00–04_*.py              # pipeline: maps, patches, census, trends, AGB stats, severity
05_trend_sensitivity.py     # trend-choice sensitivity + national-series tests
06_severity_sensitivity.py  # severity window / clean-filter sensitivity
07_compute_variance.py  # one-way and two-way η² (the only η² output)
08_make_figures.py      # figure table, Fig. 4–5, SI7–SI11, SI14, national table
run_all.py              # orchestrator (whole chain, in order)
config.example.yaml
requirements.txt
lib/                    # helpers (not a pip package)
  raster/               # agent stack, patches, AGB stats
  trends/               # Mann–Kendall + gap-fill cascade
  severity/             # regrowth-adjusted AGB loss + cascade
tests/                  # plain-python unit tests: python3 tests/test_<x>.py
  figures/              # prepare_table (join), metrics (per-cell values + SEs, shared with 07),
                        # national (aggregation, TFV-block SEs, national table), common (constants),
                        # fig_disturbances (plotting)
  variance/             # η²
```

**08 figures** need `figure_dir`, `ser_shapefile`, `france_outline_shapefile`, `kowalski_loss_csv`, `kowalski_grid_shp` and `year_start` in the config; nothing is hard-coded. Totals are in MtC.

**07 variance:** equal-weight one-way η² for rate / patch / severity (/ mean harvest age if `--harvest-age` or `disturbance_trends_with_harvest_age.csv` exists). Factors: species (TFV), region (SER), agent. Gap-filled cells excluded. MC 95% CI from row SEs (n=1000); permutation p (n=1000). Mean harvest age is harvest-only and skipped for the agent factor. It also writes `disturbance_eta2_twoway.csv`, which splits each metric's variance into four parts: unique to species (TFV), unique to region (SER), shared, and residual. Agent is a covariate, and the parts are given as % of the variance left after agent. The method is additive OLS commonality analysis, with adjusted-R² variants and type II F-tests; see `lib/variance/twoway.py`. Every MC CI (one-way and two-way) takes the spread of the η² draws and centres it on the point estimate (`recentred_ci` in `lib/variance/twoway.py`). Each draw adds noise to values that already carry their error, which lowers η², so the raw percentiles of the draws would sit below the point. The two-way table also carries spatial block-bootstrap CIs (`--n-boot`, 1000; 0 skips them), because neighbouring cells are not independent. `*_blk_*`: the SERs are resampled in whole GRECO blocks, with replacement, and a block drawn twice enters as distinct copies of its SERs. `*_pig_*`: the species categories are resampled too (two-way "pigeonhole" bootstrap for a crossed design, Owen 2007), the conservative variant. Each replicate also takes one MC draw of the row SEs. These columns are given for the unique, shared and residual parts and for the one-way η² (`oneway_species`, `oneway_region`).
