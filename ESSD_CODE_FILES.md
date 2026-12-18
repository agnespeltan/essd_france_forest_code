# ESSD code: files and what they do

Inventory of the five code folders that make the ESSD France forest products.
`config.yaml` (local paths), `__pycache__/` and `.claude/` are not listed and are not published.

Run order across folders:

```
essd_growth_curves + essd_disturbances (00)  →  essd_age_maps
essd_disturbances (00–04)  →  essd_harvest_age  →  essd_disturbances (07, 08)
all of the above  →  essd_package/build_deposit.py  →  Zenodo zips
```

Every folder has the same frame: numbered scripts (`00_…`, `01_…`) are the steps you run, `lib/` holds the code they call, `config.example.yaml` lists the paths to set (copy to `config.yaml`), `requirements.txt` the Python packages, `README.md` the documentation.

---

## 1. `essd_growth_curves/`: net AGB accumulation curves (Fig. 2, SI1, SI2, SI curve support)

Net AGB accumulation curves against age per species category (TFV) × large ecological region (GRECO), for the 25th, 50th and 75th AGB percentiles. Young ages come from stand-replacing EFDA events; older ages from GAMI on EFDA-free pixels, shifted by Δ_G. Each stratum keeps the better of Chapman–Richards (CR) and CR + linear.

### Pipeline scripts

| File | What it does |
|---|---|
| `00_materialize_year.py` | Turns the multi-band disturbance-agent stack into one map of the latest disturbance year (before the reference year). |
| `00a_warp_efda_v30.sh` | Reprojects the EFDA v3.0 agent and severity stacks onto the 30 m Lambert-93 TFV grid (paths as arguments). |
| `00b_build_efda_severity.py` | dNBR of each pixel's latest EFDA event, used by 01 to keep stand-replacing events only. |
| `00c_build_prior_events.py` | Count and largest dNBR of the earlier EFDA events of each pixel (sensitivity run `prior_events` only). |
| `01_build_efda.py` | AGB statistics by age for young stands, age = years since the stand-replacing EFDA event. |
| `02_build_gami.py` | AGB statistics by age from the GAMI age map, on EFDA-free pixels. |
| `03_delta_g.py` | Δ_G: shifts GAMI ages onto the EFDA ages by matching the AGB distributions. |
| `04_fit_curves.py` | Fits the curves on EFDA + shifted GAMI, gap-fills poor fits, writes `net_accumulation_curves_agb_greco_simple.csv` (published as `net_accumulation_curves_agb_greco.csv`: parameters, fit scores, R30, AGB80, t75, supported age range). |
| `05_sensitivity.py` | Sensitivity runs (one setting changed per run, listed in the config `sensitivity` block), scored against the NFI age-class means (validation only). |
| `06_bootstrap.py` | Bootstrap uncertainty of the curves, Δ_G redrawn in each replicate; writes the SE columns used in 07 and by the age maps. |
| `07_variance.py` | η² of R30, AGB80, t75 between species and regions: one-way, two-way partition, MC and spatial block-bootstrap CIs. |
| `08_figures.py` | Fig. 2, SI1, SI2 and the SI figures of Δ_G, curve form, curve support and sensitivity. |
| `run_all.py` | Runs 00 → 04 in order. |

### `lib/`

| File | What it does |
|---|---|
| `__init__.py` | Marks `lib` as the shared helpers of the scripts. |
| `config.py` | Reads and checks `config.yaml`. |
| `paths.py` | Turns the config entries into absolute paths. |
| `constants.py` | Scientific constants of the pipeline. |
| `raster_stats/agent_stack.py` | Agent stack → single-band latest disturbance year (cached). |
| `raster_stats/common.py` | Polygon windows and percentile helpers shared by EFDA and GAMI. |
| `raster_stats/efda.py` | EFDA AGB-by-age statistics per GRECO (stand-replacing filter, optional prior-event filter). |
| `raster_stats/gami.py` | GAMI AGB-by-age statistics per GRECO (EFDA-free pixels). |
| `fit/age_shifts.py` | Δ_G estimation (data only, no NFI). |
| `fit/preprocess.py` | Merges EFDA + GAMI, shifts GAMI ages by Δ_G, selects one TFV × GRECO series. |
| `fit/chapman_richards.py` | CR fit per stratum (shared b, c across percentiles; ordered a) and the quantile series. |
| `fit/simple.py` | The published fit: CR or CR + linear through zero, best per stratum. |
| `fit/curves.py` | Curve evaluation and headline metrics (R30, AGB80, t75), shared by all steps. |
| `fit/fill_missing.py` | Quality filter and gap-filling of rejected or missing TFV × GRECO curves. |
| `fit/pipeline.py` | input → per-stratum fit → drop / gap-fill → CSV. |
| `fit/bootstrap.py` | Bootstrap resampling of the fits. |
| `variance/eta2.py` | One-way η² with MC CIs and permutation p-values. |
| `variance/twoway.py` | Two-way partition (unique species, unique region, shared, residual) and the spatial block bootstrap; shared verbatim with `essd_disturbances`. |
| `sensitivity/__init__.py` | Reads the `sensitivity` config block, sweep folders, NFI input paths. |
| `sensitivity/nfi.py` | NFI aggregated reference tables (validation only; never used in the fit). |
| `sensitivity/sweep.py` | One refit per sensitivity run. |
| `sensitivity/metrics.py` | Scores each run against the NFI; change vs the central run. |
| `sensitivity/figures.py` | Draws the SI sensitivity figures. |
| `figures/data.py` | Loads curves, NFI series, area weights and the GRECO shapefile for the figures. |
| `figures/cr.py` | Curve formulas and derived metrics used in the figures. |
| `figures/constants.py` | Labels, colours, `RS_CARBON = 0.475`. |
| `figures/fig_growth.py` | Draws Fig. 2, SI1, SI2. |
| `figures/fig_delta_g.py` | Δ_G per forest type. |
| `figures/fig_curve_form.py` | Where CR + linear beats CR, and its effect on the metrics. |
| `figures/fig_curve_support.py` | Curve form, shape source and supported age range per TFV × GRECO. |

### `tests/`

| File | What it does |
|---|---|
| `test_fit.py` | Fit, Δ_G, stand-replacing and prior-event filters, bootstrap, variance partition (no pytest needed: functions can be called directly). |

---

## 2. `essd_age_maps/`: 30 m forest age maps for 2020 (Fig. 3, S3–S5, age-map SI)

Two published maps, each with a std raster and a flag raster: **stand** (stand age: GAMI v3.1 on the 30 m grid, gaps filled by AGB-matched donors, known ages 2020 − event year on stand-replacing EFDA v3.0 pixels) and **biomass** (biomass age: the age at which the P50 net accumulation curve, scaled by a local site factor q, reaches the mapped AGB). Sensitivity runs: `stand_gami`, `species_corrected_gami`, `species_corrected_gami_known`, `biomass_qcell`, `biomass_q1`. Needs the curves of `essd_growth_curves`, and `essd_disturbances` next to this folder (step 01 loads its `lib/raster/agent_stack.py`).

### Pipeline scripts

| File | What it does |
|---|---|
| `00_build_greco_weights.py` | Weight rasters per GRECO that fade smoothly (tanh) across region borders. |
| `01_materialize_disturbance_year.py` | Latest disturbance year ≤ 2021 from the agent stack (forest mask: AGB = 0 kept as age 0 when disturbed in 2019–2021). |
| `02_build_stand_age.py` | Published map `stand` and the sensitivity maps `stand_gami`, `species_corrected_gami`, `species_corrected_gami_known`, in one pass. `--fill-mixed` (sensitivity) fills mixed GAMI cells from donors. |
| `03_build_gami_q_native.py` | Raw site factor q and GAMI cell ages on the GAMI native grid (~70 × 100 m). |
| `04_build_q_blocks.py` | q of the published `biomass` map: median ratio AGB / S50(GAMI age + Δ_G) per ~1 km block. |
| `05_build_inversion_age.py` | 30 m age: largest integer age with q · S50(age) ≤ AGB, plateau clamp from the AGB error. `--map biomass` (default), `biomass_qcell` or `biomass_q1`. |
| `06_build_inversion_sd.py` | Age std σ = √(σ_curve² + σ_AGB²) from the curve bootstrap and the AGB-map error. Same `--map` choices. |
| `07_validate_age_maps_ign.py` | All maps against IGN aggregated age-class tables (France, GRECO, species). Validation only. |
| `08_figures.py` | Article figures. |
| `s1_shrink_cell_q.py` | Sensitivity map `biomass_qcell`: one shrunk q per GAMI cell; then 05 and 06 with `--map biomass_qcell`. |
| `run_local.sh` | Runs 01–08 on a local machine (`--sensitivity`, `--window`). |

### `lib/`

| File | What it does |
|---|---|
| `products.py` | The maps: keys, folders, file names, display names; `from_legacy` maps the names used before 2026-12-15. |
| `config.py` | Reads and checks `config.yaml`. |
| `cli.py` | Shared command-line options (`--config`, `--window`). |
| `constants.py` | Nodata values and other shared constants. |
| `naming.py` | Output file names. |
| `curves.py` | Growth-curve tables, TFV recoding, GRECO ids. |
| `weights/distance_masks.py` | Builds the tanh distance weights (00). |
| `raster/disturbance_year.py` | Latest disturbance year capped to the keep window (01). |
| `gami_a/build.py` | Step 02: GAMI age at 30 m, known ages, flags, std (calibrated σ for `stand`). |
| `gami_a/fill.py` | AGB-matched donor fill of GAMI gaps (pure functions). |
| `gami_q/common.py` | Shared pieces: settings, paths, curves, forest mask, GAMI native grid. |
| `gami_q/blend.py` | GRECO-blended P50 curves per pixel, on the bookkeeping's integer tables. |
| `gami_q/native.py` | Step 03: raw q on the native grid. |
| `gami_q/blocks.py` | Step 04: q per ~1 km block. |
| `gami_q/age30.py` | Step 05: 30 m age from q and AGB. |
| `gami_q/sd.py` | Step 06: age std. |
| `gami_q/shrink.py` | Step s1: shrunk q per GAMI cell. |
| `validation/ign.py` | Readers for the IGN aggregated tables. |
| `validation/compare.py` | Step 07: maps × IGN tables. |
| `figures/common.py` | Figure settings and style; lists the figures. |
| `figures/rasters.py` | One pass over the published rasters → figure cache (5 km medians, histograms). |
| `figures/maps.py` | Age maps, gap map, std maps. |
| `figures/paper.py` | Fig. 3 and S3–S5 in the layout of the first version. |
| `figures/validation.py` | Figures against IGN tables and the NFI plot extraction; sensitivity summary. |
| `__init__.py` files | Package markers. |

### `tests/`

`test_gami_a.py` (step 02), `test_gami_q.py` (steps 03–06, s1), `test_validation.py` (step 07).

---

## 3. `essd_disturbances/`: disturbance rate, patch size, severity (Fig. 4–5, SI7–SI11, SI14)

Per species category (TFV) × ecological region (SER) × agent (harvest / natural), 1999–2024, with SER → GRECO → France gap-filling.

### Pipeline scripts

| File | What it does |
|---|---|
| `00_materialize_latest_year.py` | Latest disturbance year + agent maps from the multi-band agent stack. |
| `01_build_patches.py` | Yearly disturbed area and patch statistics per TFV × SER × agent. |
| `01b_build_forest_area.py` | Forest area per TFV × SER from the TFV map (denominator of the rate). |
| `02_fit_trends.py` | Mann–Kendall + Theil–Sen trends of rate and patch size, **2020 levels, their errors and slope types** → `disturbance_trends.csv`. |
| `03_build_agb_stats.py` | AGB percentiles before (2021–2024) and after (2016–2019) disturbance. |
| `04_compute_severity.py` | Relative and absolute AGB loss (severity) with uncertainties → `disturbance_severity.csv`; published statistic `severity_stat` (default mean − ½(q05 + mean)), median and plain-mean versions as extra columns. |
| `05_trend_sensitivity.py` | Trend sensitivity (min years 8/10/12, start 1999/2000/2001, window 2000–2022, per-agent and single 2020-level modes) and direct tests of the national annual series (Hamed–Rao, classic MK, block permutation). |
| `06_severity_sensitivity.py` | Severity sensitivity to the before/after windows, the before-cohort clean filter, the statistic (median / mean) and a ΔNBR stand-replacing filter on both cohorts (ΔNBR of the latest event from the EFDA v3.0 severity stack, built by 00). |
| `07_compute_variance.py` | η² (one-way and two-way species vs region) for the disturbance metrics and mean harvest age; the only η² output. |
| `08_make_figures.py` | Joins trends + severity; Fig. 4–5, SI7–SI11, SI14; national totals `disturbance_national_uncertainty.csv` (MtC; natural-rate SE from the national annual series) and `disturbance_national_series_se.csv`. |
| `run_all.py` | Runs the whole chain in order (05–06 with `--with-sensitivity`). |

### `lib/`

| File | What it does |
|---|---|
| `config.py` | Reads and checks `config.yaml`. |
| `constants.py` | Shared constants. |
| `levels.py` | **One rule for the 2020 levels**, per agent (`level_mode`): harvest = Sen line at 2020, natural = period mean (mean rate, median fragment size); the Sen-line value is kept as `<metric>_2020_line`. Used by 02, the figures and 07. |
| `raster/agent_stack.py` | Agent stack → latest year + latest agent (cached). |
| `raster/patches.py` | Yearly patch statistics. |
| `raster/forest_area.py` | Forest TFV × SER area census. |
| `raster/agb_stats.py` | AGB percentiles per disturbance-year window. |
| `raster/geometry.py` | Raster windows around each SER polygon. |
| `raster/jobs.py` | Runs SER polygons in parallel. |
| `trends/mann_kendall.py` | Mann–Kendall test, Theil–Sen slope on calendar years, SEs. |
| `trends/pipeline.py` | Trend fitting with the SER → GRECO → France cascade; calls `levels.add_2020_levels`. |
| `trends/national.py` | National annual disturbed-area series, the SE of its period mean (SD / √n_eff) and a block-permutation test of its Sen slope; used by 05 and by 08 for the national natural-rate SE. |
| `severity/agb_loss.py` | Severity definition and uncertainties. |
| `severity/pipeline.py` | Severity with the SER → GRECO → France cascade. |
| `variance/eta2.py` | One-way η², Monte Carlo CIs, permutation p-values. |
| `variance/twoway.py` | Two-way partition species vs region (agent as covariate). |
| `variance/pipeline.py` | Builds the metric table (gap-filled rows masked) and runs η². |
| `figures/prepare_table.py` | Joins trends + severity into the figure table. |
| `figures/common.py` | Column names, colours, labels and other constants shared by the figure modules. |
| `figures/metrics.py` | Per-cell 2020 levels, slopes, disturbed area, severity in carbon and total loss with SEs; shared by 08 and 07. |
| `figures/national.py` | National and regional aggregation (weights, TFV-block SEs, national-series SE for natural) and the national table. |
| `figures/fig_disturbances.py` | Draws Fig. 4–5, SI7–SI11 (plotting only). |
| `figures/fig_annual_series.py` | Fig. SI14: raw annual rate and fragment-size series for 4 example SER strata (rebuilt as in 02) beside the Sen line, period level and published 2020 level; writes `disturbance_example_annual_series.csv`. |
| `__init__.py` files | Package markers. |

---

## 4. `essd_harvest_age/`: mean harvest age (Fig. 6, SI12, SI13)

Formerly `essd_rotation`. NFI ages of harvested trees, attached to the disturbance strata.
Harvest age = NFI age (AGE13) + species age correction (`corr_age`, 3–9 yr) + 2.5 yr (half the 5-yr revisit interval). TFV×SER means are shrunk toward the TFV×GRECO mean (empirical Bayes).

### Pipeline scripts

| File | What it does |
|---|---|
| `00_build_harvest_ages.py` | Aggregates NFI harvested-tree ages into stratified tables (trees, plots, mean, median, SD, IQR, plot-clustered SE, final- vs partial-cut split, per-stem mean) and writes the national diagnostics. |
| `01_attach_harvest_age.py` | Shrinks SER means toward GRECO, attaches the mean harvest age to the disturbance strata with the SER → GRECO → France cascade and species aliases; adds the source label, the gap-filling spread, the total SE and the coverage table. |
| `02_merge_combined_table.py` | Merges trends + harvest age with patch-size fits and severity into the `Data_clean` tables. |
| `03_sensitivity.py` | Sensitivity to tree weighting (NFI weight W) and a hold-out test of the GRECO / national gap fill. |
| `04_make_figures.py` | Fig. 6, SI12, SI13 and the manuscript values CSV. |
| `run_all.py` | Runs 00 → 04 (`--start-at`, `--skip`). |

### `data/` (lookup tables shipped with the code)

| File | What it does |
|---|---|
| `espar_corr_age.csv` | Age correction per NFI species code (ESPAR): `ess, latin, french, corr_age`. |
| `espar_to_tfv.csv` | NFI species code → TFV species category. |
| `melange_label_to_tfv.csv` | Mixed-stand labels → TFV. |

### `lib/`

| File | What it does |
|---|---|
| `config.py` | Reads `config.yaml` and applies the defaults. |
| `constants.py` | Defaults, output file names, figure names, TFV groups and labels. |
| `strata.py` | SER code ↔ number, GRECO letter, agent labels. |
| `cli.py` | `--config` parsing shared by the scripts. |
| `nfi/species.py` | Loads the ESPAR → TFV and age-correction lookups. |
| `nfi/harvest_ages.py` | Builds the stratified NFI harvest-age tables and diagnostics (00). |
| `harvest_age/se.py` | Sampling SE of the mean harvest age (plot-clustered, finite-sample correction on the plot count). |
| `harvest_age/shrink.py` | SER → GRECO empirical-Bayes shrinkage and leave-one-SER-out contrasts. |
| `harvest_age/attach.py` | Cascade attach onto the trend cells, gap-fill SD, coverage table (01). |
| `harvest_age/merge.py` | Joins patch-size fits and severity (02). |
| `harvest_age/sensitivity.py` | Tree-weighting sensitivity and gap-fill hold-out test (03). |
| `figures/fig_harvest_age.py` | Draws Fig. 6, SI12, SI13; manuscript values (04). |
| `__init__.py` files | Package markers. |

### `tests/`

| File | What it does |
|---|---|
| `test_harvest_age.py` | Clustered SE, between-stratum variance, leave-out moments, W-weighted mean, shrinkage, cv estimate, plot cut share. |

---

## 5. `essd_package/`: Zenodo deposit

| File | What it does |
|---|---|
| `build_deposit.py` | Adds the species and region codes to every published CSV (`TFV_num`, IGN `TFV` code, `TFV_name`, `GRECO_num`, `GRECO`, `SER_num`, `SER`), orders the columns, checks keys and codes, writes the four product zips and `tfv_codes.csv` / `ser_codes.csv`; with `--age-map` rebuilds `age_map.zip` from the stand and biomass maps (age, std, flags) and reports which files differ from the previous zip. Computes no values. |
