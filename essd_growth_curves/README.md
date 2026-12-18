# ESSD net AGB accumulation curves

Build GRECO × TFV AGB–age statistics from 30 m rasters, then fit one net accumulation curve per forest
type × ecological region, through zero, on stand-replacing disturbances (EFDA) and GAMI ages
aligned on them (Δ_G). The NFI is used only to validate the curves, never to fit them.

They are **net AGB accumulation curves**: AGB against time since the last stand-replacing event in the
managed forest as observed, so thinning, selective logging and diffuse mortality are already inside
them. They are not biological (gross) growth curves: subtracting separate partial-removal losses
from them without first grossing the curve up by those losses counts those losses twice.

## Terms

| Name               | Meaning                                                                     |
| ------------------ | --------------------------------------------------------------------------- |
| **EFDA**           | Stand age = years since the latest stand-replacing disturbance before `reference_year` |
| **GAMI**           | Mean age map for older (EFDA-free) stands                                   |
| **Δ_G**            | Shift of GAMI ages that aligns them on EFDA ages (one value per TFV)        |
| **GRECO**          | Ecological region (`GRECO` → stats column `grid`)                           |
| **TFV**            | Forest-type code                                                            |
| **reference_year** | AGB epoch (default 2020)                                                    |

## Pipeline

```text
00a_warp_efda_v30.sh    →  EFDA v3.0 agent + severity stacks warped to the 30 m L93 grid (once)
00_materialize_year.py  →  latest disturbance year (one GeoTIFF)
00b_build_efda_severity.py → ΔNBR of that event (from the v3.0 severity stack)
00c_build_prior_events.py  → earlier EFDA events per pixel (count, max ΔNBR; sensitivity only)
01_build_efda.py        →  growth_stats_efda_sr_greco.parquet   (stand-replacing EFDA)
02_build_gami.py        →  growth_stats_gami_greco.parquet
03_delta_g.py           →  age_shifts_agb_simple.csv (+ _strata.csv)
04_fit_curves.py        →  net_accumulation_curves_agb_greco_simple.csv
05_sensitivity.py       →  sensitivity_simple/  (Δ_G band, Δ_G = 0, c = 3, setting and ΔNBR sweeps; vs NFI)
06_bootstrap.py         →  <curves>_bootstrap.csv, <curves>_uncertainty.csv  (--merge: into the curves CSV)
                           --delta-g: + Δ_G redrawn → *_bootstrap_dG.csv, *_uncertainty_dG.csv, age_shifts_*_draws.csv
07_variance.py          →  <curves>_eta2_variance.csv, <curves>_eta2_twoway.csv
08_figures.py           →  Fig. 2, SI1, SI2, Δ_G, curve-form, curve-support and sensitivity figures
run_all.py              →  00 → 00b → 04 in order
```

```bash
bash 00a_warp_efda_v30.sh /path/to/EFDA_v3.0 /path/to/Features_30m   # once (GDAL)
python3 run_all.py                       # 00–04 (01–02: stats_workers, ~1–4 GB each)
python3 05_sensitivity.py --workers 8
python3 06_bootstrap.py --n-boot 200 --merge --workers 12
python3 06_bootstrap.py --n-boot 200 --merge --workers 12 --delta-g
python3 07_variance.py
python3 08_figures.py                    # or --only paper | delta_g | curve_form | sensitivity
```

Every script takes `--config` (default `./config.yaml`; template `config.example.yaml`).
Tests: `python -m pytest tests -q` (`tests/test_fit.py`).

## Inputs

All rasters on a common **30 m** grid **aligned with AGB** (same CRS / extent / pixels). Only the EFDA v3.0
stacks are warped onto it (`00a`, from EPSG:3035); everything else is read as is.
Required: TFV, EFDA v3.0 agent and severity stacks (warped by `00a`, nearest, same warp for both), GAMI age, AGB,
GRECO shapefile. `figures.area_parquet` (TFV × GRECO pixel counts) for gap-fill and weights.
NFI: IGN aggregated age-class tables only (`figures.nfi_species_csv`, `figures.nfi_greco_csv`);
needed by 05, optional for the figures.

## Method

**Year map (`00`).** Agent bands reduced to the latest disturbance year `< reference_year`.

**Stand-replacing EFDA (`01`).** AGB percentiles 5…95 per GRECO × TFV × disturbance year, keeping
pixels whose EFDA event has dNBR = NBR_pre − NBR_post ≥ `efda_min_abs_dnbr` (0.27, Key & Benson moderate-low limit;
a one-sided test on NBR loss: the 2,944 event pixels with an NBR gain ≥ 0.27 are never kept).
The ΔNBR is read from the EFDA v3.0 severity band of the event year itself (`00b`). At ages 2–4 these pixels carry ~0–8 Mg/ha, against
16–26 for milder events, so the curves go through zero with no baseline subtraction.

**GAMI (`02`).** Same strata on EFDA-free pixels, by GAMI age. EFDA-free means no EFDA event of any
agent or severity since 1985, so old stands with a detected partial disturbance never enter the fit.

**Δ_G (`03`, `lib/fit/age_shifts.py`).**
- Stratum Δ_G: shift s ∈ [−40, 25] minimising the distance between the EFDA AGB distribution at
  30–35 yr and the GAMI distribution over the same window moved by s.
- Reliable stratum: ≥ `delta_g_min_pixels` (300) EFDA pixels at 30–35 yr and a real minimum (cost
  rises ≥ 10 % on both sides).
- TFV value: median of its reliable strata if ≥ 3 and the median lies strictly more than
  `delta_g_edge_margin` (5 yr) inside the search range; otherwise the median of all reliable strata
  of its group, broadleaf or conifer (`delta_G_source` = `group` or `group (edge)`).
- Island forests (`delta_g_group_tfv`: TFV 111, 222) always take the group value (`group (set)`):
  their GAMI AGB is flat with age, so the match has no clear minimum; their strata stay out of
  the group median.
- The quartiles `delta_G_q25` / `delta_G_q75` give the Δ_G band (05): the spread between GRECOs.
- `delta_G_se_boot`, `delta_G_ci95_lo` / `_hi`: bootstrap of the TFV value (its strata resampled
  with replacement, median recomputed; 2,000 draws). It is the uncertainty of the TFV value,
  not of a pixel's shift; the pixel-level error of each stratum's shift is not included.

**Fit (`04`, `lib/fit/simple.py`).** EFDA ages ≥ 2 and GAMI ages > 35 (before the shift; then
+ Δ_G). Per TFV × GRECO, quantiles τ = 25 / 50 / 75 with shared b, c:

- `cr`: AGB_τ(t) = a_τ (1 − e^{−bt})^c, a_τ non-decreasing;
- `cr_linear`: AGB_τ(t) = a_τ (1 − e^{−bt})^c + d_τ t, a_τ, d_τ ≥ 0 and both non-decreasing in τ
  (one NNLS on their increments across τ), so the 25 / 50 / 75 % curves never cross;
- `best` (default): both forms on every stratum; CR + linear only where its AIC is lower than
  CR's by more than `best_daic` (2). Columns `curve_form`, `aic_cr`, `aic_crl`.

c ≥ `c_min` = 1 (S-shaped curve with a plateau; a stated assumption: c < 1 gives an infinite
growth rate at t = 0) and c ≤ `c_max` = 10 (numerical: at large c, (1 − e^{−bt})^c ≈ a Gompertz
curve delayed by ln(c)/b, so b and c trade off; the bound only shapes the first decade). Swept:
c ≤ 5 and c ≤ 20 (`c_max`), c = 1 (`c_fixed`). Over the whole series most
strata would take c < 1 (median 0.66), driven by the slow rise at old ages, while young
stand-replacing EFDA alone is S-shaped (log-log slope ≈ 1.3). Fixing c = 3 (Robinson et al. 2025:
exponent 1/(1 − m), m = 0.67) is a sensitivity run: it raises the fit error by ~40 % and does not
change early growth against the NFI. Two more sensitivity runs keep the central form rule
(`best`): c fixed at 1 (exponential approach, no lag) and `simple.curve_family: mono`, which
replaces (1 − e^{−bt})^c by 1 − c′e^{−bt} (monomolecular with a free intercept AGB(0) = a (1 − c′),
0 < c′ ≤ 1, with or without + d·t). It is stored as c = −c′ ∈ [−1, 0): the sign of c tells
`lib/fit/curves.py` which family to evaluate, and c = −1 is CR with c = 1.
`simple.curve_family: logistic` fits a / (1 + c e^{−bt}) [+ d·t] (c ∈ [0.01, 10⁴], AGB(0) =
a / (1 + c)); its c cannot be told from CR's, so its rows carry `curve_family = logistic` and the
curve functions take `family="logistic"` (`row_family(row)`).

Tail trim above 90 yr (unshifted ages). A stratum whose b sits on a bound (0.01 or 1 yr⁻¹) takes
the (b, c) of its TFV fitted on all its strata and refits a, d (`shape_source = species`; b = 1
means the early rise is a step whose shape the data cannot fix). Fits with
min(R²₂₅, R²₅₀, R²₇₅) ≤ `r2_min` (0.2) are dropped; missing TFV × GRECO with area are gap-filled
from the same GRECO group, else J/K → F, B/F → G (`gap_filled`, `fill_source`, `fill_level`).

**Metrics (`lib/fit/curves.py`, used everywhere).** Defined for both forms:

| Metric   | Definition                              |
| -------- | --------------------------------------- |
| `R30`    | AGB(30) / 30                            |
| `AGB80`  | AGB(80) (≈ the NFI ≥ 60-yr class)       |
| `t75`    | age at which AGB = 0.75 · AGB80         |

t75 replaces the half-time (AGB80 / 2): RS curves rise too fast in their first 10–20 yr (AGB
maps overestimate low biomass), which biases the half-time ~10 yr short against the NFI; at 75 % of
AGB80 the young part matters little (bias ≈ 0 over the 11 NFI species curves). Read the RS curves
with care below ~20 yr.

In the curves CSV they are in dry Mg/ha (`R30_τ`, `AGB80_τ`, `t75_τ`); figures, variance and
the NFI scores use MgC (× 0.475).

**Sensitivity (`05`, `lib/sensitivity/`).** Central run (04 output), Δ_G q25 / q75 / 0, CR with
c = `c_sensitivity` (3), and the sweeps of `sensitivity.settings` (c = 1, c ≤ 5 / 20, the mono and logistic families, tail trim, R² threshold, b
bound, GAMI switch age, AIC margin, one forced form for all strata (CR only / CR + linear only),
b = 1 without the TFV-shape fallback, the stand-replacing threshold dNBR (0.10, 0.44), and the
prior-event filter `efda_prior_events` on young pixels (`sr`: no earlier event with dNBR ≥ 0.27, i.e.
one stand-replacing event only; `any`: no earlier EFDA event at all; raster from `00c`); the
old-age tail trim is swept on its age (off, 70–130 yr), tolerance δ and patience). A ΔNBR run
or prior-event run needs its own EFDA statistics and Δ_G table: 05 builds them on first use under
`sensitivity_simple/<sweep>/` (01 with `stats_workers`; 03), then reuses them.
Each run refits all curves with one change and is scored
against the NFI age-class means: area-weighted median curve per species (TFV) and per GRECO vs
the class means (AGB RMSE / bias), and R30, AGB80, t75 on both sides (NFI: linear
interpolation through (0, 0), ≥ 60-yr class at 80 yr). `sensitivity_summary.csv` holds national
values, Δ% vs central and median per-stratum Δ%; `delta_g_band.csv` the per-stratum Δ_G band.

**Bootstrap (`06`, `lib/fit/bootstrap.py`).** Per fitted stratum, the age points (q25, q50, q75
of one age together) are resampled B times and refit with the stratum's central form (no form
re-selection; species-shape strata keep their b, c). Per stratum: fit SE / 95 % CI of R30, AGB80,
t75, the between-stand spread (q75 − q25)/1.349 and the total. `--merge` adds them to the
curves CSV (backup `*.pre_bootstrap.csv`).

With `--delta-g` every draw also redraws the TFV's Δ_G (same draw for all GRECOs of a TFV, same
age-point resample as without it) and shifts the GAMI ages by Δ_G(draw) − Δ_G(central). The
results go to separate columns with the suffix `_dG` (`R30_se_fit_dG`, `AGB80_ci95_lo_fit_dG`,
`t75_sd_total_dG` …); the fit-only columns and 07 are unchanged. The Δ_G draws are saved
(`age_shifts_agb_simple_draws.csv`) so that downstream can reuse the same draw.

**Count Δ_G once.** The A1 age map uses the same Δ_G, and an error in Δ_G shifts the ages and the
curves together, so much of it cancels. Used with that age map, take the fit-only columns and
one Δ_G term (or the same Δ_G draw on both sides); never add `*_dG` to a separate Δ_G term.
Used alone (e.g. with GAMI ages + Δ_G), take the `*_dG` columns.

**Variance (`07`, `lib/variance/`).** Equal-weight one-way η² (species TFV vs GRECO) of R30, AGB80,
t75 over the fitted strata; 95 % CI from MC draws of each value's bootstrap SE (`--mc envelope`:
uniform within the 25–75 % curves), label-permutation p-values; two-way partition (unique species,
unique region, shared, residual; OLS commonality). CIs are recentred on the point estimate.
The two-way table also carries spatial block-bootstrap CIs (`--n-boot`, 1000; 0 skips them),
because neighbouring strata are not independent. `*_blk_*`: the GRECOs are resampled whole,
with replacement, and a GRECO drawn twice enters as two distinct regions. `*_pig_*`: the
species categories are resampled too (two-way "pigeonhole" bootstrap for a crossed design,
Owen 2007), the conservative variant. Each replicate also takes one MC draw of the bootstrap
SEs. These columns are given for the unique, shared and residual parts and for the one-way η².

## Outputs

`net_accumulation_curves_agb_greco_simple.csv`, one row per TFV × GRECO:

| Column                                   | Meaning                                               |
| ---------------------------------------- | ----------------------------------------------------- |
| `a_τ`, `b_τ`, `c_τ`, `d_τ`               | Curve parameters (dry Mg/ha; d = 0 for CR)            |
| `curve_form`, `aic_cr`, `aic_crl`        | Chosen form and both AICs                             |
| `R30_τ`, `AGB80_τ`, `t75_τ`           | Metrics                                               |
| `AGB30/80/xmax/150/200_τ`                | Curve values; `xmax` = oldest supported (shifted) age |
| `R2_τ`, `RMSE_τ`, …                      | Diagnostics                                           |
| `delta_G`, `delta_G_source`              | Δ_G applied to GAMI ages                              |
| `R30_se_fit` … / `R30_se_fit_dG` …       | Bootstrap: fit only / fit + Δ_G redrawn (06)          |
| `shape_source`, `asymptote_supported`    | Fallback flag; data reach 90 % of a                   |
| `gap_filled`, `fill_source`, `fill_level`| `0` fitted · `1` gap-filled; donor                    |

**Usage: do not extrapolate a curve beyond its `age_max_supported`.** Past that age no data constrain it: with CR + linear (99 % of forest area) AGB keeps rising as d·t, and with CR the plateau is set by the parameter bounds. `age_max_supported` (Δ_G-shifted years), `curve_form`, `shape_source` and `gap_filled` are mapped per TFV × GRECO in `Figure_SI_curve_support.png`.

**Downstream readers must use d·t** (`curve_form = cr_linear`): `essd_age_maps` does; the
bookkeeping CR reader and `essd_package/build_deposit.py` still read a, b, c only.

Figures (`figure_dir`): `Figure_2_agb_growth_species_regions_metrics.png`,
`Figure_SI1_growth_metrics_by_species_class.png`, `Figure_SI2_growth_metrics_by_ecological_region.png`,
`Figure_SI_delta_G.png`, `Figure_SI_curve_form.png` (where CR + linear beats CR; CR-only vs
CR + linear-only metrics), `Figure_SI_curve_support.png` (`curve_form`, `shape_source`,
`age_max_supported` per TFV × GRECO; gap-filled cells hatched), `Figure_SI_sensitivity.png` (per-stratum change vs the central run) and
`Figure_SI_sensitivity_nfi.png` (each run vs the NFI age-class means, per species and per GRECO:
RS − NFI in % for R30, AGB80, t75, and AGB RMSE; unit spread in `*_units.csv`).

## Layout

```text
00–08_*.py, run_all.py
config.example.yaml
lib/fit/          age_shifts, preprocess, chapman_richards (CR solver), simple (forms, VP), curves (metrics),
                  fill_missing, bootstrap, pipeline
lib/raster_stats/ year map, EFDA, GAMI stats
lib/sensitivity/  runs, NFI loading and scoring, figure
lib/variance/     η², two-way partition
lib/figures/      paper figures, Δ_G, curve-form and curve-support figures
tests/test_fit.py
```
