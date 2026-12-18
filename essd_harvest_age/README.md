# ESSD mean harvest age

Mean age at harvest per forest type (TFV) × small ecological region (SER), from the French
NFI, attached to the disturbance strata of `essd_disturbances` (Fig. 6, SI12, SI13).

**This is a mean harvest-age estimate, not a rotation length:** the NFI records every
harvested tree, thinnings and selection cuts included (formerly `essd_rotation`, "rotation
period"; the bookkeeping run-tag letter `o` is unchanged).

## Run

```bash
cd essd_harvest_age
python3 -m pip install -r requirements.txt
cp config.example.yaml config.yaml      # edit the paths
python3 run_all.py                      # 00 → 04, about 15 s
```

| Step | Script | Writes (in `output_dir`) |
|---|---|---|
| 00 | `00_build_harvest_ages.py` | `age_coupe_*_NFI.csv`, `harvest_age_diagnostics_NFI.csv` |
| 01 | `01_attach_harvest_age.py` | `mean_harvest_age.csv`, `disturbance_trends_with_harvest_age.csv`, `mean_harvest_age_coverage.csv` |
| 02 | `02_merge_combined_table.py` | `disturbance_trends_with_harvest_age_and_size_frequency.csv`, `…_size_frequency_and_severity.csv` |
| 03 | `03_sensitivity.py` | `harvest_age_sensitivity_weighting.csv`, `harvest_age_fill_holdout*.csv` |
| 04 | `04_make_figures.py` | Fig. 6, SI12, SI13 (in `figure_dir`), `mean_harvest_age_manuscript_values.csv` |

`run_all.py --start-at 01` reuses the NFI tables; `--skip 03` leaves out a step. Rerun from
01 whenever `disturbance_trends.csv` changes. Python ≥ 3.10. Tests: `python3 tests/test_harvest_age.py`.

## Inputs

| Input | Used by |
|---|---|
| NFI `PLACETTE.csv`, `ARBRE.csv` (`nfi:` in the config) | 00. Only plot id, campaign and SER from PLACETTE (no coordinates); species, target flag, AGE13, W, VEGET/VEGET5 from ARBRE |
| `data/espar_to_tfv.csv`, `data/espar_corr_age.csv` | 00: species → pure and mixture TFVs; species age to reach 1.30 m |
| `disturbance_trends.csv` (`trends_csv`) | 01: the TFV × SER × agent cells |
| `patch_size_selected_mle.csv`, `disturbance_severity.csv` (in `output_dir`) | 02 |
| SER shapefile, France outline | 04 |

`data/melange_label_to_tfv.csv` documents the mixture labels (80, 90, 100, 200). TFV 200
(mixed conifers) is built from NFI as 80 ∪ 90, not by alias.

## Config

| Key | Role (default) |
|---|---|
| `age_offset` | `age = AGE13 + corr_age + age_offset` (**2.5**: half the 5-yr revisit interval) |
| `min_count` | A stratum is used only with more cored harvested trees than this (**5**) |
| `ser_shrinkage` | Shrink TFV×SER means toward TFV×GRECO (**true**) |
| `final_cut_share` | Final-cut-like plot: at least this share of its first-visit trees cut (**0.75**) |
| `include_mixtures` | A tree also counts in its mixture TFV 80 / 90 / 100 (**true**) |
| `tfv_aliases` | Sparse TFV ← denser donor species (table below) |
| `outputs` | Optional file-name overrides (defaults: `DEFAULT_OUTPUTS` in `lib/constants.py`) |

## Method

### 00 NFI harvest ages

Trees harvested between the two visits of a plot (`coupe == 1`: living → harvested from
VEGET / VEGET5), cored (`AGE13`, `CIBLE != 0`, `AGE13 < max_age13`). Harvest age =
`AGE13 + corr_age + age_offset`: the tree's own cored age at 1.30 m at the first visit, +
the species age to reach 1.30 m, + 2.5 yr. Every remeasured plot is revisited exactly 5
years later, so a harvest falls on average 2.5 yr after coring (a uniform harvest date adds
an SD of 1.4 yr per tree).

Tables by TFV, TFV×GRECO, TFV×SER (and forest-wide by SER, GRECO, national, each tree once):
trees, plots, mean, median, SD, IQR, plot-clustered SE (`se_clustered`, CR1 sandwich; 1.39
cored harvested trees per plot), final- vs partial-cut split, and the per-stem mean
`mean_w` (weighted by the NFI tree weight W) for the sensitivity.

`harvest_age_diagnostics_NFI.csv` (7,661 trees on 5,521 plots, first visits 2005–2022):

* **Final vs partial cuts.** PRELEV5 (partial / clear cut) exists only from 2010, so the
  share of the plot's trees cut is used. 43 % of the trees are on final-cut-like plots.
  Nationally these trees are younger (57 yr) than on partial-cut plots (77 yr), mostly a
  species effect (poplar and pine plantations are clear-cut young). Within species,
  partial cuts are thinnings in conifer plantations (younger: maritime pine 36 vs 50 yr,
  Douglas 40 vs 49 yr) and selection / regeneration cuts in fir–spruce and mixed broadleaf
  (older: 87 vs 61, 84 vs 57 yr).
* **Harvested vs surviving cored trees** on the same plot: plot-mean AGE13 difference
  −0.8 ± 0.5 yr (median 0, 3,024 plots). Harvested trees do not stand out from the other
  cored (target-stand) trees of their plot.

### 01 Attach to the disturbance cells

1. **Species aliases**: sparse TFVs take a denser donor's ages (`tfv_aliases`).
2. **SER → GRECO shrinkage.** A SER stratum holds a median of 19 trees, and about half of
   the difference between a SER mean and its GRECO mean is sampling noise (03 hold-out).
   Each TFV×SER mean m_s (SE s_s) is shrunk toward its TFV×GRECO mean m_G (SE s_G):
   w = τ²/(τ² + s_s²), m̂ = w·m_s + (1 − w)·m_G, SE² = w·s_s² + (1 − w)²·s_G². The true
   between-SER SD grows with age, so τ = cv·m_G, with one cv (0.157) estimated by moments
   from leave-one-SER-out contrasts. Median w: 0.39 (6–10 trees), 0.60 (11–20), 0.73
   (21–50), 0.86 (> 50); median shift 1.8 yr (90 % < 8.6 yr), largest for few-tree, very
   old SER means (e.g. 159 → 115 yr with 6 trees).
3. **Cascade** (strata with `count > min_count`): TFV×SER → TFV×GRECO → national TFV.
4. **Uncertainty.** Sampling SE = plot-clustered SE × finite-sample correction on the plot
   count. Gap-filled cells add `harvest_age_fill_sd`, the moment estimate of the spread
   around the donor: between SERs of the TFV within the GRECO (GRECO fill), between
   GRECOs (national fill), and between TFVs of the same broad class (deciduous / conifer)
   for species aliases. `mean_harvest_age_err_total` = √(err² + fill_sd²) is the published
   uncertainty; bookkeeping uses the sampling SE `mean_harvest_age_err`.
5. Natural cells get NaN; the trends' rate `gap_filled` is kept.

| Target ← donor | Forest type |
|---|---|
| 401 ← 100 | open deciduous |
| 402 ← 200 | open conifers |
| 111 ← 100 | mixed deciduous in island |
| 222 ← 200 | mixed conifers in island |
| 310 ← 100 | mainly deciduous |
| 320 ← 200 | mainly conifers |
| 403 ← 401 | open mixed (after 401) |
| 58 ← 200 | mountain / stone pines (sparse NFI) |

21 of 28 TFVs have direct NFI ages; the 8 aliases cover the rest.

**Coverage** (`mean_harvest_age_coverage.csv`): 2,024 harvest cells (86 SERs), none missing.

| Source | Cells | % forest area | Median trees | Median plots | SE sampling (yr) | SE total (yr) |
|---|--:|--:|--:|--:|--:|--:|
| direct (TFV×SER, shrunk) | 449 | 67.3 | 19 | 15 | 5.5 | 5.5 |
| large region (GRECO) | 593 | 10.1 | 44 | 34 | 7.7 | 10.6 |
| national | 365 | 2.7 | 28 | 21 | 2.8 | 11.8 |
| species alias (at SER) | 493 | 17.0 | 34 | 23 | 5.8 | 23.5 |
| species alias + large region | 115 | 2.7 | 66 | 48 | 7.6 | 24.8 |
| species alias + national | 9 | 0.2 | 3,042 | 2,190 | 0.8 | 20.0 |
| **all** | **2,024** | **100** | 34 | 24 | 5.8 | 9.8 |

SEs are forest-area weighted. NFI has 450 TFV×SER strata with more than 5 trees; one (TFV
80, SER 411) has no mapped TFV-80 forest, hence 449 direct cells.

### 02 Merge

Left-joins the patch-size fits (`mle_gap_filled`) and the severity (`severity_gap_filled`,
incl. `severity_stat`, `mean_before`, `mean_after`) on TFV × SER × agent.

### 03 Sensitivity

* **Tree weighting.** The published mean weights every harvested cored tree equally.
  Weighting by W (stems ha⁻¹ a tree stands for; small trees are sampled on smaller discs
  and get larger W) gives the mean per harvested stem: national 59.3 yr instead of 74.4
  (−15.1), TFV groups −11 to −17 yr. It is dominated by the many small stems removed in
  thinnings.
* **Gap filling (hold-out).** Each direct TFV×SER stratum (unshrunk) is predicted from its
  TFV×GRECO stratum without its own trees (437 strata), and from the national TFV stratum
  for comparison (449). GRECO fill: bias +0.2 yr, RMSE 15.6 yr (24 % of the mean), r = 0.81;
  national fill: bias −1.3 yr, RMSE 21.4 yr (32 %), r = 0.62, so filling at GRECO first is
  justified. The 95 % interval from sampling SEs alone covers 73 % (GRECO) and 55 %
  (national) of the held-out strata, with the fill SD 88 % and 87 %: the fill SD is
  somewhat optimistic (heavy-tailed errors; half of the strata have < 20 trees).

### 04 Figures

Harvest cells only, forest-area weighted. Aggregate SEs treat cells of the same TFV as
fully correlated and different TFVs as independent. Error bars and SI12 use
`mean_harvest_age_err_total`; CIs are 1.96 × SE. SI13 is ordered by increasing TFV forest area.

| File | Paper |
|---|---|
| `Figure_6_mean_harvest_age.png` | Fig. 6 |
| `Figure_SI12_relative_uncertainty_mean_harvest_age.png` | Fig. SI12 |
| `Figure_SI13_mean_harvest_age_by_species_category.png` | Fig. SI13 |

Manuscript values (`mean_harvest_age_manuscript_values.csv`): national 74 [68, 81] yr;
Les Landes 42, Corsica 58, southern Alps 94; poplar 29, maritime pine 44, beech 108,
larch 130 [61, 199].

## Columns of `mean_harvest_age.csv`

| Column | Meaning |
|---|---|
| `TFV`, `ser`, `GRECO`, `agent`, `total_area` | Cell keys and forest area |
| `mean_harvest_age` | Mean harvest-age estimate (yr) |
| `mean_harvest_age_err` | Sampling SE (after shrinkage for SER cells; donor sample if gap-filled) |
| `mean_harvest_age_raw`, `mean_harvest_age_err_raw` | SER cells: unshrunk NFI mean and SE |
| `harvest_age_shrink_weight` | SER cells: weight on the SER mean (1 − w on the GRECO mean) |
| `harvest_age_fill_sd` | Extra SD of gap-filled cells (0 for SER cells) |
| `mean_harvest_age_err_total` | √(err² + fill_sd²), the published uncertainty |
| `harvest_age_sd`, `n_trees`, `n_plots` | SD of tree ages, trees and plots of the sample used |
| `share_final_cut`, `mean_final_cut`, `mean_partial_cut` | Final- vs partial-cut split of that sample |
| `harvest_age_gap_filled` | `0` TFV×SER · `1` TFV×GRECO · `2` national TFV · `3` species alias at SER |
| `harvest_age_source` | `direct`, `large region`, `national`, `species alias`, `species alias + large region`, `species alias + national` |

η² variance partitioning (incl. mean harvest age): `essd_disturbances/07_compute_variance.py`.

## Layout

```text
00_build_harvest_ages.py … 04_make_figures.py   run_all.py
config.example.yaml   requirements.txt
data/                 ESPAR → TFV map, species age corrections
lib/
  config.py  constants.py  strata.py  cli.py
  nfi/          species.py, harvest_ages.py          (00)
  harvest_age/  se.py, shrink.py, attach.py (01), merge.py (02), sensitivity.py (03)
  figures/      fig_harvest_age.py                    (04)
tests/          test_harvest_age.py
```
