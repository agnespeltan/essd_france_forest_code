# ESSD France forest code

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25396497.svg)](https://doi.org/10.5281/zenodo.25396497)

Python pipelines for species- and region-specific **net AGB accumulation curves**, **forest age**, **disturbance** metrics, and **mean harvest age** for metropolitan French forests (30 m, reference year 2020). Companion code to Pellissier-Tanon et al., *Earth System Science Data* (submitted).

**Code DOI:** [10.5281/zenodo.25396497](https://doi.org/10.5281/zenodo.25396497) · **GitHub:** https://github.com/agnespeltan/essd_france_forest_code

## Packages

| Package | Role |
|---------|------|
| [`essd_growth_curves`](essd_growth_curves/) | EFDA/GAMI stats → net AGB accumulation curves through zero (GRECO × TFV), fitted on stand-replacing EFDA events; NFI for validation only |
| [`essd_age_maps`](essd_age_maps/) | 30 m age maps for 2020: **stand age** (GAMI + known EFDA ages) and **biomass age** (inversion of the net accumulation curves), each with std and flags |
| [`essd_disturbances`](essd_disturbances/) | Rates, fragment sizes, disturbance severity (TFV × SER × agent), trend and severity sensitivity tests |
| [`essd_harvest_age`](essd_harvest_age/) | NFI harvest ages → mean harvest age on disturbance strata, SER means shrunk to GRECO (formerly `essd_rotation`) |
| [`essd_package`](essd_package/) | Adds species and region codes to the pipeline tables, zips and checks the Zenodo deposit |

Each package has `config.example.yaml`, `requirements.txt`, and its own README. Copy the example config to `config.yaml` and set local paths (inputs are not redistributed). [`ESSD_CODE_FILES.md`](ESSD_CODE_FILES.md) lists every file and what it does.

## Data (Zenodo)

Published products (CSVs + age GeoTIFFs) are on Zenodo (separate deposit from this code):

- **DOI:** [10.5281/zenodo.24394141](https://doi.org/10.5281/zenodo.24394141)
- Archives (version 3): `net_accumulation_curves.zip`, `age_map.zip`, `disturbance_rate_patches.zip`, `disturbance_severity.zip`, `mean_harvest_age.zip`, plus `tfv_codes.csv` / `ser_codes.csv`
- Version 3 matches this code (revision after the ESSD review). Its README lists the changes from version 2.

**Data license:** CC BY 4.0

## Paper

Pellissier-Tanon, A., Xu, Y., Ritter, F., Besic, N., Ciais, P.  
*Species- and region-specific growth curves, forest age, and disturbance trends for French forests at 30 m resolution (2020).*  
Earth System Science Data (submitted).

## Authors

| Name | ORCID |
|------|-------|
| Agnès Pellissier-Tanon | [0000-0003-0840-0933](https://orcid.org/0000-0003-0840-0933) |
| Yidi Xu | [0000-0003-1528-4256](https://orcid.org/0000-0003-1528-4256) |
| François Ritter | [0000-0001-6123-2145](https://orcid.org/0000-0001-6123-2145) |
| Nikola Besic | [0000-0002-2597-4042](https://orcid.org/0000-0002-2597-4042) |
| Philippe Ciais | [0000-0001-8560-4943](https://orcid.org/0000-0001-8560-4943) |

**Contact:** Agnès Pellissier-Tanon — agnes.pellissier-tanon@lsce.ipsl.fr  
Laboratoire des Sciences du Climat et de l’Environnement (LSCE), France

## License

This repository is released under the [MIT License](LICENSE).  
Redistributed lookup tables under `essd_harvest_age/data/` are small species-mapping helpers for the pipeline (not NFI microdata).
