# ESSD age maps — forest age of France in 2020 at 30 m

Two published maps, each with a std raster and flags:

| Map | What the age is | Folder (under `output_dir`) |
|-----|-----------------|-----------------------------|
| `stand` | **Stand age**: GAMI v3.1 cell age (~100 m) on the 30 m grid, GAMI gaps filled by AGB-matched donors, and the known age (2020 − event year) on stand-replacing EFDA v3.0 pixels. Same quantity as the NFI dominant-tree age. | `Age_map_stand/` |
| `biomass` | **Biomass age**: the age at which the pixel's P50 net accumulation curve, scaled by a local site factor q, reaches the mapped AGB. q is the median ratio AGB / S50(GAMI age + Δ_G) per ~1 km block. A carbon-state age on the curves' axis, younger than the stand age wherever AGB is low for the age (thinning, irregular stands, partial disturbance). | `Age_map_biomass/` |

Sensitivity runs (`Age_map_sensitivity/`):

| Key | Name | What it is | Folder | Before 2026-12-15 |
|---|---|---|---|---|
| `stand_gami` | Stand age, GAMI only | stand age without the known ages | `gami/` | A0 |
| `species_corrected_gami` | Species-corrected GAMI | stand_gami + Δ_G(TFV): GAMI moved onto the growth curves' age axis | `gami/` | A1 |
| `species_corrected_gami_known` | Species-corrected GAMI + known ages | species_corrected_gami with the known ages | `gami/` | A1k |
| `biomass_qcell` | Biomass age, q per cell | biomass age with one shrunk q per GAMI cell instead of 1 km blocks | `biomass_qcell/` | H1 |
| `biomass_q1` | Biomass age, q = 1 | pure inversion of the P50 curve | `biomass_q1/` | B1 |

The published maps were `A0k` (stand) and `H1k` (biomass). Keys, folders, file names (`forest_age_<key>_30m.tif`)
and display names are defined in `lib/products.py`; `products.from_legacy` maps the old names (e.g. in the NFI plot
extraction's columns).

The first ESSD package (age from AGB alone on the GRECO curves: `forest_age_central/upper/lower.tif`) is archived,
runnable as before, in `Analysis_bookkeeping/archive_age_map_biomass/`.

## Terms

| Name | Meaning |
|------|---------|
| **GRECO** | Ecological region (letters A–K) |
| **SER** | Sylvo-ecoregion (finer than GRECO) |
| **TFV** | Forest-type code (BD Forêt) |
| **S50** | P50 net AGB accumulation curve a(1 − e^(−bt))^c + d·t of a TFV in a GRECO (d = 0 for `curve_form = cr`, fitted d for `cr_linear`); per pixel, blended over its GRECO weights |
| **Δ_G** | per-TFV shift putting GAMI ages on the curves' age axis (time since a stand-replacing event; column `delta_G` of the curves CSV, about −25 to +5 yr) |
| **native cell** | GAMI v3.1 grid cell (EPSG:4326, 0.000889°, ~70 × 100 m) |
| **q** | site factor: observed AGB / S50(GAMI age + Δ_G) (a stock ratio, not a growth rate) |
| **t_max** | plateau cutoff per pixel: above it the age is not identifiable from AGB (σ_t/t > 1) |

## Pipeline

```text
AGB + TFV + GRECO shp + net accumulation curves (P50 + bootstrap) + agent stack + SER + EFDA v3.0 + GAMI v3.1
   │
   ├─ 00_build_greco_weights.py           GRECO/greco_{A..K}_weights.tif (soft GRECO weights)
   ├─ 01_materialize_disturbance_year.py  latest_disturbance_year_le2021_30m.tif (forest mask)
   │
   ├─ stand ────────────────────────────────────────────────────────────────────────────────────────────
   │  02_build_stand_age.py         GAMI cell age at 30 m, gaps filled, known ages   → Age_map_stand/
   │                              (same pass: stand_gami, species_corrected_gami, species_corrected_gami_known → Age_map_sensitivity/gami/)
   │
   ├─ biomass ────────────────────────────────────────────────────────────────────────────────────────────
   │  03_build_gami_q_native.py   GAMI cell age and raw q on the native grid       → Age_map_biomass/gami_q_native.tif
   │  04_build_q_blocks.py        q per ~1 km block                                → Age_map_biomass/gami_q_blocks.tif
   │  05_build_inversion_age.py   30 m age: max t with q · S50(t) ≤ AGB            → forest_age_biomass_30m.tif, _flags, _q
   │  06_build_inversion_sd.py    std: curve bootstrap with Δ_G ⊕ AGB error       → forest_age_biomass_sd_30m.tif, _sd_flags
   │
   ├─ sensitivity (optional) ─────────────────────────────────────────────────────────────────────────
   │  s1_shrink_cell_q.py         per-cell shrunk q                                → Age_map_sensitivity/biomass_qcell/
   │  05 / 06 --map biomass_qcell  age and std
   │  05 / 06 --map biomass_q1     age and std (q = 1)    → Age_map_sensitivity/biomass_q1/
   │
   ├─ 07_validate_age_maps_ign.py  all maps vs IGN aggregated age classes         → Age_map_validation_nfi/
   └─ 08_figures.py               article figures                                 → Age_map_figures/
```

```bash
cd essd_age_maps
cp config.example.yaml config.yaml                          # edit paths
./run_local.sh --window 10000 16000 4096 4096               # test window: 02–06 (outputs in window_10000_16000/)
./run_local.sh                                              # France: 01–07, the two published maps
./run_local.sh --sensitivity                                # France, with the sensitivity maps biomass_qcell and biomass_q1
python3 05_build_inversion_age.py --map biomass_q1                  # one step, one map
```

Run scripts from this directory (they import `lib/`). Python ≥ 3.10; packages in `requirements.txt`
(`pip install -r requirements.txt`). Step 01 loads `lib/raster/agent_stack.py` of `essd_disturbances`, so keep that
folder next to this one; the curves come from `essd_growth_curves` (read from `output_dir`). Every step takes `--config`; steps 02–06
and s1 take `--window ROW COL H W` (30 m window, outputs in `window_ROW_COL/` of each folder).

### Output files

| Folder | Files |
|--------|-------|
| `Age_map_stand/` | `forest_age_stand_30m.tif`, `forest_age_stand_sd_30m.tif`, `forest_age_stand_flags_30m.tif`, `known_age_30m.tif`, `forest_age_stand_report.txt`, `forest_age_stand_hist10.csv`, `gami_a_fill_test.parquet` |
| `Age_map_biomass/` | `forest_age_biomass_30m.tif`, `forest_age_biomass_sd_30m.tif`, `forest_age_biomass_flags_30m.tif`, `forest_age_biomass_sd_flags_30m.tif`, `forest_age_biomass_q_30m.tif`; intermediates `gami_q_native.tif` (shared by all inversion maps), `gami_q_blocks.tif`; reports |
| `Age_map_sensitivity/gami/` | `forest_age_stand_gami_30m.tif`, `forest_age_species_corrected_gami_30m.tif`, `forest_age_species_corrected_gami_known_30m.tif`, their `_sd_30m.tif`, `forest_age_gami_flags_30m.tif` (all flag bits) |
| `Age_map_sensitivity/biomass_qcell/`, `biomass_q1/` | same names as biomass with the map's key; biomass_qcell also `gami_q_shrunk.tif` |

Ages and std: int16 years, nodata −9999 (non-forest). Flags: uint8, 255 = non-forest. The q rasters: int32
q × 1000.

## Forest mask and curves

**Forest mask (30 m):** valid TFV (`0→100`, or `0→51` in the Landes SER 621; `400→401`; `≥500` dropped),
valid AGB, a GRECO weight ≥ `weight_min_permille` (20 ‰) in some GRECO, and not AGB = 0 unless the latest
disturbance year is in `disturbance_keep_years` (2019–2021: recent clear-cuts keep age 0).
A 30 m pixel belongs to the native GAMI cell that contains its centre.

**Curves:** the CR + linear curves of `essd_growth_curves` (`net_accumulation_curves_agb_greco_simple.csv`), read with
their linear term: S(t) = a(1 − e^(−bt))^c + d·t, d = `d_50` where `curve_form = cr_linear`, 0 where `cr` (any
other form is refused), so the age maps invert the fitted curve. A pixel's S50 is the blend Σ_g w_g S50_g / Σ_g w_g
of its TFV's P50 curves over the GRECOs g with weight ≥ 20 ‰ that have a curve for that TFV. A pixel with no such
layer uses the fallback TFV (100 broadleaf / 200 conifer; flag 32 of the inversion maps).

## stand — stand age (step 02, `lib/gami_a/`)

- **GAMI pixels (95.7 % of forest):** the age of the GAMI v3.1 native cell holding the pixel centre (raw values,
  no resampling: the effective resolution is GAMI's ~100 m).
- **Gap fill (4.3 %:** forest pixels whose cell has no GAMI age, mostly small, sparse, low-AGB fragments outside
  GAMI's own mask): pixel-weighted median GAMI age of donor pixels with the same TFV group (pure / mixed,
  deciduous / conifer) or TFV and the same AGB class (0-10-20-40-60-90-130-180+ Mg/ha), from the first level with
  enough donors: ~1 km tile, ~5 km tile (≥ 5 donor cells), SER, GRECO, national TFV (≥ 20 px). Donors are the
  forest pixels of GAMI cells not next to a GAMI hole; tiles are aligned on the full grid. One pass over the
  forest pixels: levels 1–2 and the national donor tables strip by strip; the pixels left for levels 3–5 (< 1 %)
  are resolved after the pass and set in a raster-only copy of the outputs. `--with-nn` also writes the
  nearest-donor-cell fill (sensitivity).
- **Known ages (7.2 %):** the growth curves' own EFDA v3.0 event: the latest event before `known_ref_year`
  (2020; `rasters.efda_year`) with dNBR = NBR_pre − NBR_post ≥ `known_min_abs_dnbr` (0.27, one-sided: NBR gains are not kept; `rasters.nbr_change`, NBR change ×
  `known_dnbr_scale` = 1000) and no later event in the disturbance-year map (≤ 2021); age = 2020 − event year
  (flag 32). GAMI misses most of these clear-cuts: on them, GAMI is a median 31 yr older than the known age.
  The known ages alone are in `known_age_30m.tif` (true age axis).
- **GAMI edge cells** (next to a GAMI hole or non-forest; 11–21 % of forest pixels in test windows) have about
  half the interior GAMI age at the same AGB. They keep their GAMI age (flag 8); `--fill-edges` fills them from
  the donors instead.
- **Mixed GAMI cells** (flag 128): cells less than 75 % forest (`gami_a.mixed_max_f`; forest share = forest pixels /
  land pixels among the 30 m pixels of the cell; 13.6 % of forest pixels). At the same 30 m forest AGB their
  GAMI age is about 0.4 × that of fully forested cells at f < 0.5 and 0.7 × at f 0.75–0.99: GAMI's ~100 m age is
  pulled young where the cell is part forest. Part of that may be real (small woods, hedgerows, recent forest), so
  they keep their GAMI age. Filling them from donors (`--fill-mixed`, sensitivity) moves stand further from the
  IGN age classes (France TVD 12.3 → 13.1, GRECO 11.9 → 14.7 at f < 0.75; 0–19 yr 9.1 → 6.4 % vs IGN 10.7 %).
- **Fill test:** interior cells of a fixed 5 % of 3 × 3-cell blocks are held out (never donors), filled as gaps
  and compared with their GAMI age (report, `gami_a_fill_test.parquet`).
- **Std:** stand_gami σ (`forest_age_stand_gami_sd_30m.tif`, as published): GAMI v3.1 std of the cell
  (`gami_a.gami_std`) on GAMI pixels; the donor spread (P84 − P16) / 2 at the fill level used on filled pixels
  (= σ for a normal spread, robust to skew). This σ is far too small: on 5,119 NFI plots (2020 campaign; plot age
  vs map age, no coordinates used here) the stand-age error is RMSE 45 yr against a median σ of 10 yr, about 4.5 × σ,
  and only 20 % of the plots fall within ±1σ. GAMI is a ~100 m cell age, bilinear at 30 m: it smooths the age
  differences between neighbouring stands, and its σ does not include that between-stand spread.
- **Calibrated stand std** (`forest_age_stand_sd_30m.tif`): √(σ² + σ₀²) with σ₀ = 40 yr (`gami_a.sigma0`); 1 yr
  (`known_sd`) on known-age pixels. GAMI's σ is 0 on about half the known-age pixels, so no scale factor can
  calibrate it; a fixed term is added. σ₀ is fitted on the EFDA known ages of events before Hansen (1985–1999,
  known ages 21–35 yr; GAMI uses Hansen losses from 2001), as the value that puts 68 % of them within ±1σ. The same
  fit on 2000–2019 events also gives 40 yr, and σ₀ stays at 36–41 yr in every 5-yr known-age class. It uses no NFI
  data. Independent check on 4,660 NFI plots without a known age: 67 % within ±1σ, 93 % within ±2σ (NFI age
  0–40 yr: 67 / 96 %; 40–120 yr: 73–77 / 97–99 %), but stands older than 120 yr are under-covered (120–150 yr:
  48 / 86 %; > 150 yr: 12 / 47 %), where the map is 35–90 yr too young. The species_corrected_gami σ adds σ₀ the
  same way. The report gives the coverage on the known ages (columns σ_cal) and the fill test.
- **Flags** (uint8): bits 0–2 fill level (0 GAMI, 1 ~1 km, 2 ~5 km, 3 SER, 4 GRECO, 5 national, 6 unfilled),
  8 edge cell, 32 known age, 128 mixed GAMI cell; 255 not forest. `forest_age_gami_flags_30m.tif` also has the species_corrected_gami bits 16 (species_corrected_gami
  clipped at 0) and 64 (species_corrected_gami > age_max_supported of the stratum).
- **Sensitivity stand_gami / species_corrected_gami** (same pass): stand_gami = stand without the known ages; species_corrected_gami = max(stand_gami + Δ_G(TFV), 0), std
  √(σ_GAMI² + σ_ΔG²) with σ_ΔG the bootstrap se of the TFV's Δ_G (`gami_a.delta_g_se_csv`, `delta_G_se_boot`);
  species_corrected_gami_known = species_corrected_gami with the known age where there is one (std `known_sd` there), as stand is stand_gami with the known ages.

## biomass — biomass age (steps 03–06, `lib/gami_q/`)

**Between-stand variability.** The biomass age does not take the age spread between stands from GAMI. q is one
site factor per ~1 km block (median AGB / S50 over its undisturbed pixels): it moves the block's curve to the
local productivity and stocking. As a block median, q does not absorb the differences between stands of the
block. Within a block, each 30 m pixel is inverted on that curve from its own AGB, so
stands with more or less biomass than the block median get an older or younger age. The between-stand spread
that GAMI smooths out is thus carried by the AGB map, and the std (06) adds the AGB error and the curve error.

**03 raw q and GAMI cell ages** (`native.py`): for each native cell with a GAMI age A_c,
q_c = median_i AGB_i / S50_i(max(A_c + Δ_G(TFV_i), 0)) over its reference pixels: forest pixels with AGB > 0 and
no detected disturbance since 1985. The median of the pixel ratios makes the median 30 m age of the cell's
reference pixels equal to A_c (exact for one curve, since age is monotone in AGB). Bands: q, gami_age, agb_mean,
s50_mean, n_agb_px, n_forest_px, edge (GAMI cell next to a GAMI hole), dlnS50_dt, n_ref_px, q_sum_ratio (ratio of
sums ΣAGB / ΣS50, for comparison). Shared by biomass, biomass_qcell and biomass_q1.

**04 q per ~1 km block** (`blocks.py`): reference pixels as in 03 in the reference cells (interior, GAMI age ≥
`ref_min_age` = 40 yr, no upper cap; edge cells read ~half the interior age). Per block of native cells
(`gami_q.blocks.sizes`: ~1 km = 10 × 15 cells, then ~5 km = 50 × 75) the median pixel ratio if the block has ≥
`min_cells` (5) reference cells, else the next coarser block, else the national median; ln q bilinear between the
centres of the finest blocks. Nationally 99.2 % of reference pixels get the q of their own ~1 km block.

**05 30 m age** (`age30.py`): the bookkeeping's age-from-AGB rule on its integer tables (kg/ha, round(1000 · S),
ages 0..`max_age`): age = largest integer t with q · S50(t) ≤ AGB, so S50(age) ≤ AGB / q < S50(age + 1).
AGB = 0 → 0. No cap.
Plateau clamp: with a relative AGB error ε (`agb_rel_error`, 0.30, the same ε as the std), σ_t/t = ε · S / (t · dS/dt) on
the blend of the clamp curves (P50 a, b, d and the median c of the bootstrap draws in
`net_accumulation_curves_agb_greco_simple_bootstrap.csv`; best-fit c if none). t_max is the last integer age with σ_t/t ≤ 1, so
the clamp applies only where the age stays unidentifiable up to `max_age`; ages above t_max are set to t_max. With
d > 0, σ_t/t can exceed 1 in a window at young ages and drop below 1 again at old ages (dS/dt → d): such a curve is
not clamped (keeping the first crossing instead would cut, at ε = 0.30, every older pixel of 45 CR + linear
curves to 4–52 yr). For plain CR the two rules agree. Unclamped old ages on `cr_linear` curves rest on d·t, beyond
the curve's `age_max_supported` (flag 64).
**30 m q:** `forest_age_biomass_q_30m.tif`, int32 = round(1000 · q) of the pixel's native cell (≥ 1). The ages are
computed with this stored q, so a user reading q_int / 1000 with the same curves gets S50(age) ≤ AGB / q <
S50(age + 1) back. The age map carries the tags `q_map` and `run_id`; the q raster carries the same `run_id`,
`q_scale = 1000` and `age_map`.
Flag bits: **1** gap cell (no GAMI age; q of its location), **2** clamped (age is a lower bound), **4** AGB ≥ q ·
asymptote (never set where a blended curve has d > 0), **8** no AGB / no q, **16** AGB = 0, **32** fallback TFV
curve, **64** age > age_max_supported of the stratum (oldest age in the curve-fit data, blended over the GRECO
weights): the age is kept but extrapolated; 255 = not forest.

**06 std** (`sd.py`): σ = √(σ_curve² + σ_AGB²). Both terms are tables, so the per-pixel work is a gather:
- σ_curve: bootstrap draws that also redraw Δ_G (`gami_q.sd_bootstrap_csv`, the `_dG` draws: a_50, b, c, d_50 and
  the draw's Δ_G offset), (P84 − P16) / 2 of the draw ages; upper side open where P84 never reaches the target.
  The age sits where AGB / q = S50(t0) with q anchored at A* = max(GAMI cell age, `ref_min_age`) + Δ_G (q comes
  from the reference cells); with draw k the anchor moves by its Δ_G offset and q rescales,
  t_k = S_k⁻¹(S50(t0) · S_k(A* + off_k) / S50(A*)), so the curve's level cancels and only its shape and Δ_G
  remain (table curve × anchor × age, 0–300 yr). With block q the anchor is the pixel's own cell
  (approximation); gap cells take the q = 1 term t_k = S_k⁻¹(S50(t0)).
- σ_AGB: ages where the P50 curve reaches S(t0)·(1 ± `gami_q.agb_rel_sd`) (0.30: MAE 60 Mg/ha on a reference
  mean of 250 Mg/ha, × 1.25 for a normal error), (t+ − t−) / 2; open where t+ passes the plateau clamp t_max.
- Pixels blending GRECO layers take Σ_g w_g σ_g(t0).
- Sd flags: 1 AGB upper side open, 2 curve upper side open, 4 no bootstrap draws.

## Sensitivity maps

- **stand_gami, species_corrected_gami, species_corrected_gami_known**: written by step 02 (above).
- **biomass_qcell** (`s1_shrink_cell_q.py`, `shrink.py`), one q per GAMI cell: ln q = w ln q_raw + (1 − w) m, with
  m = median ln q_raw of reference cells within ~1 km (10 × 15 cells; fewer than `min_n` → ~5 km, then SER, GRECO,
  national), w = τ²/s² from the scatter s = 1.4826 · MAD(ln q_raw − m) per 10-yr GAMI age class (τ = smallest s);
  gap cells, edge cells and q_raw = 0 take m. The moving median uses a binned CDF (bins of 0.05 in ln q).
  Bands: q, w, q_local, sd_lnq, level. Then `05` and `06 --map biomass_qcell` (σ_curve anchored on the cell's own age).
- **biomass_q1**: `05` and `06 --map biomass_q1`, q = 1 (σ_curve: t_k = S_k⁻¹(S50(t0))).

## 07 Validation against IGN age classes (`lib/validation/`)

Validation only: the maps are never calibrated on NFI, and only IGN aggregated tables are read (no plot data,
no plot coordinates). One pass over the maps (stand, biomass and the sensitivity maps that exist) builds 1-yr age
histograms per map × GRECO (dominant soft weight) × TFV code (`age_hist.npz`; `--report-only` reuses it).
Compared with:

- France: `validation.ign_national`, 20 stand-age classes (area; temporarily cleared counted 0–5 yr; no measured
  trees and undefined excluded);
- per GRECO: `validation.ign_greco` (production forest; 0-19 / 20-39 / 40-59 / 60+);
- per TFV group and main species: `validation.ign_species` (same classes). IGN has no pure / mixed split, so the
  four TFV groups are compared with IGN broadleaf or conifer; species rows match the IGN main species with the TFV
  code of its pure stands (1 oak, 9 beech, 10 chestnut, 51 maritime pine, 52 Scots pine, 61 fir + spruce,
  64 Douglas).

GRECO and species shares use point counts, because IGN masks small classes as `n.s.` in the area column.
Distance: TVD = ½ Σ |share map − share IGN| (pp). Outputs in `validation.out_dir` (`Age_map_validation_nfi/`):
`age_maps_vs_ign_{france,greco,tfv}.csv`, `age_maps_vs_ign_report.txt`, `age_maps_vs_ign_france_greco.png`,
`age_maps_vs_ign_tfv.png`. Caveat: the NFI age is the age of the dominant trees; biomass is an AGB-equivalent age,
which reads younger wherever AGB is low for the age.

## 08 Article figures (`lib/figures/`)

Layout and style of the first ESSD version (boxed axes, bold panel letters, purple–blue–green–gold–red age scale
with an inset colour bar, black GRECO borders, viridis for std, Spectral for differences; stand blue, biomass red, NFI
green). One pass over the published rasters (~2 min) caches per ~5 km block (167 px) the median age and std of
stand and biomass, the forest and known-age pixel counts, the age × std histograms, and per GRECO (dominant weight) ×
TFV code the 1-yr histograms of age, max(age − std, 0) and age + std (`figures_cache.npz`; `--reuse` skips it).
Curves: map histograms smoothed with a 5-yr Gaussian kernel, band = envelope of the three curves; NFI: Gaussian
kernel on the IGN class areas (France 10 yr on 20 classes; regions and species 20 yr on 10-yr classes, 60+ at
80 yr), band ± 95 % CI. Map blocks are shown where forest covers ≥ `min_forest_share` (10 %) of the block.
Figures in `article_figures.out_dir` (absolute or under `output_dir`; here `Resultat_France/Figures/ESSD_simple/`), the cache in `article_figures.cache_dir` (`Age_map_figures/`):

| File | Content |
|---|---|
| `Figure_3_forest_age_map.png` | a France, area per year of age: stand, biomass, NFI; b stand, c biomass at 5 km; d age per composition class × region (stand bar P25–P75, bubble at the median sized by area; biomass median ◇) |
| `Figure_SI3_age_uncertainty.png` | a stand, b biomass median std / median age per block; c stand − biomass |
| `Figure_SI4_age_kde_by_species.png` | area per year of age per species (TFV ↔ NFI main species as in the first version): stand, biomass, NFI, with areas |
| `Figure_SI5_age_kde_by_greco.png` | same per GRECO |
| `fig_age_maps.png` | a, b stand and biomass, median age per 5 km block; c stand − biomass; d–g 30 m zooms: box 1 the block with the most known-age clear-cuts inside older forest, box 2 the largest stand − biomass gap in old forest (or `article_figures.zooms`) |
| `fig_age_vs_ign.png` | a France, area per year of age (maps: 1-yr histograms smoothed at 5 yr; NFI: kernel of 10 yr on the IGN class midpoints, band 95 % CI); b, c share ≥ 60 yr per GRECO and per type / species |
| `fig_age_vs_nfi_plots.png` | NFI plot extraction: a, b map vs NFI age (density, median and P25–P75 per 10-yr bin); c median error per NFI age class (numbers: plots); d share of plots with \|map − NFI\| ≤ k·std; e median error and P25–P75 per NFI species group of the plot's main species (`esspreg16`, groups with ≥ 30 plots; skipped without that column) |
| `fig_age_std.png` | a, b median std per 5 km block; c std by age (median, P10–P90) |
| `figSI_age_sensitivity.png` | all maps: TVD vs IGN, MAE, bias and rank correlation vs NFI plots (maps missing from the extraction have no NFI point) |
| `figSI_age_vs_nfi_plots_all.png` | panels a, b of the NFI plot figure for every map in the extraction |

The NFI plot figures read only the user's extraction (`article_figures.nfi_extraction`: plot id, NFI age, map
values; no coordinates) and are skipped without it; plots with NFI age 0 or without a map age are left out, and
`age_maps_vs_nfi_plots_metrics.csv` gives the metrics. Captions belong in the manuscript (no text in the figures).

**00 weights:** signed distance from GRECO polygon edges → tanh soft weights in [0, 1000] (`max_distance_km`, 30).
**01 disturbance year:** latest year ≤ 2021 from the agent multilayer.

## Config

See `config.example.yaml`. Same roots as the other `essd_*` packages (`features_root`, `output_dir`).

- `rasters`: `agb`, `tfv`, `ser`, `agent_multilayer` (relative to `features_root`); `disturbance_year`
  (relative to `output_dir`); `nbr_change`, `efda_year` (the growth curves' EFDA v3.0 event rasters, step 02).
- `growth_curves_csv`: P50 curves from `essd_growth_curves` (under `output_dir`).
- `products`: output folders `stand`, `biomass`, `sensitivity`.
- `gami_a` (02): `known_min_abs_dnbr`, `known_ref_year`, `known_dnbr_scale`, `gami_std`, `delta_g_se_csv`,
  `known_sd`.
- `gami_q` (03–06, s1): `gami_native` (GAMI v3.1 mean age, native grid), `bootstrap_csv`, `ref_min_age`,
  `blocks` (04), `min_n` and `levels` (s1), `agb_rel_error` (05), `agb_rel_sd` and `sd_bootstrap_csv` (06),
  `max_age` (1000), `weight_min_permille` (20). The last two must match the bookkeeping's `MAX_AGE_YEARS` and
  `GRECO_WEIGHT_MIN_PERMILLE`.
- `validation` (07): `out_dir`, `ign_national`, `ign_greco`, `ign_species` (IGN aggregated CSV exports).
- `article_figures` (08): `out_dir`, `cache_dir`, `nfi_extraction`, `france_shapefile` (default `France.shp` next to the GRECO
  shapefile), `block_px` (167), `min_forest_px` (200), `zooms` (`auto` or two `[row0, col0]`), `zoom_px` (334),
  `min_forest_share` (0.1, the map figures of Fig. 3 and S3), `dpi` (300).

## Layout

```text
essd_age_maps/
  00_build_greco_weights.py, 01_materialize_disturbance_year.py
  02_build_stand_age.py                                     stand (+ stand_gami, species_corrected_gami, species_corrected_gami_known)
  03_build_gami_q_native.py, 04_build_q_blocks.py,
  05_build_inversion_age.py, 06_build_inversion_sd.py     biomass (+ biomass_qcell, biomass_q1 with --map)
  07_validate_age_maps_ign.py
  08_figures.py                                           article figures
  s1_shrink_cell_q.py                                     per-cell q of the sensitivity map biomass_qcell
  run_local.sh, config.example.yaml, requirements.txt
  lib/products.py                          the maps: keys, folders, file names
  lib/config.py, cli.py, naming.py, constants.py
  lib/curves.py                            curve tables, TFV recoding, GRECO ids
  lib/weights/, lib/raster/                00, 01
  lib/gami_a/                              fill (donor tables, cascade), build (02)
  lib/gami_q/                              common, blend (bookkeeping curve blend), native (03), blocks (04),
                                           age30 (05), sd (06), shrink (s1)
  lib/validation/                          ign (IGN table readers), compare (07)
  tests/test_gami_q.py, tests/test_gami_a.py, tests/test_validation.py
```
