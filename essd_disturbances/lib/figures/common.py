"""Constants shared by the disturbance figures, the national aggregation and the row metrics."""

from __future__ import annotations

import numpy as np
from matplotlib.lines import Line2D

from lib.levels import PATCH_PIXEL_AREA_HA

# Severity: conservative AGB loss (Mg/ha biomass in CSV → MgC ha$_\mathrm{D}^{-1}$ below)
AGBD_LOSS_COLUMN = 'agbd_lost_conservative'  # Options: 'agbd_lost_conservative' or 'agbd_lost'
RELATIVE_AGBD_LOSS_COLUMN = f'relative_{AGBD_LOSS_COLUMN}'
# Local AGB-loss intensity: disturbance rate × absolute severity (MgC ha$_\mathrm{F}^{-1}$)
RATE_X_SEVERITY_COLUMN = 'rate_x_severity'
PATCH_COUNT_WEIGHT_COLUMN = 'patch_count_2020'  # weight for patch-size means
RATE_X_SEVERITY_ERROR_COLUMN = f'{RATE_X_SEVERITY_COLUMN}_error'
_REL_AGBD_STD = 'relative_agbd_lost'
_REL_AGBD_CONS = 'relative_agbd_lost_conservative'
_REL_AGBD_COLUMNS = (_REL_AGBD_STD, _REL_AGBD_CONS, RELATIVE_AGBD_LOSS_COLUMN)
MEAN_HARVEST_AGE_COLUMN = 'mean_harvest_age'
MEAN_HARVEST_AGE_ERROR_COLUMN = 'mean_harvest_age_err'
_PATCH_PIXEL_AREA_HA = PATCH_PIXEL_AREA_HA  # 30 m pixel = 0.09 ha
_DOT_WHISKER_OFFSET = 0.2
_DOT_MARKERSIZE = 11
_DOT_MARKER_ALPHA = 1.0
_DOT_BOX_ASPECT_TFV = 0.6
_LEGEND_MARKERSIZE = _DOT_MARKERSIZE + 3
_AXIS_TICK_LABELSIZE = 14
_LEGEND_FONTSIZE = 14
_MAP_CBAR_TICK_FONTSIZE = 14
# Inset colorbar geometry in map-axes fractions (MT panel i reference).
_MAP_CBAR_X = 0.9
_MAP_CBAR_Y = 0.5
_MAP_CBAR_WIDTH = 0.03
_MAP_CBAR_HEIGHT = 0.4
_CLIP_ANNOT_FONTSIZE = 11
_XTICK_LABEL_PAD = 40
_HARVEST_AGE_MID_TITLE_X_FRAC = 0.82  # between exploitability and mean-harvest-age maps, biased right
_HARVEST_MARKER = 'o'
_NATURAL_MARKER = 's'

# AGB map uncertainty (Mg/ha biomass). Set False to use quantile SE only (strip if baked into CSV).
INCLUDE_AGB_MAP_ERROR = False
AGB_MAP_SIGMA_MG_HA = 60.0
AGBD_LOSS_MAP_SIGMA_MG_HA = np.sqrt(2.0) * AGB_MAP_SIGMA_MG_HA
CARBON_FRACTION = 0.475
# Kowalski / Planet AGBD loss on 10 km ETRS89-LAEA grid (Europe → clipped to France)
# Normal approximation: 95% CI = estimate ± z * SE
NATIONAL_CI_Z_95 = 1.96
# Relative-uncertainty map masking (unused): was grey when area < 0.2% and rel. unc. > 200%
_REL_UNC_AREA_MASK_PCT = 0.2
_REL_UNC_MASK_PCT = 200.0
_REL_UNC_VMAP_CAP = 300.0

# Single-quantity SE, including rate × severity and carbon flux: TFV-block of the row-level
# errors. Carbon flux is a sum; the others are area-weighted means.
# Relative trends are formed at aggregation: 100 × mean(slope) / mean(2020 level).
TFV_COL = 'TFV'

# Forest type mapping dictionary
dict_group_en = {
    0.: 'New cut',
    1.0: 'Deciduous oak', 6.0: 'Evergreen oak', 9.0: 'Beech', 10.0: 'Chestnut', 14.0: 'Locust',
    19.0: 'Poplar',
    49.0: 'Other deciduous', 100.0: 'Mixed deciduous', 111.0: 'Mixed deciduous\nin island',
    51.0: 'Maritime pine', 52.0: 'Scotch pine', 53.0: 'Austrian pine', 57.0: 'Aleppo pine',
    58.0: 'Mountain\n& stone pines',
    81.0: 'Other pines', 80.0: 'Mixed pines',
    61.0: 'Fir & spruce', 63.0: 'Larch', 64.0: 'Douglas',
    91.0: 'Other non pine', 90.0: 'Mixed non pine',
    200.0: 'Mixed conifers', 222.0: 'Mixed conifers\nin island',
    310.0: 'Mainly deciduous', 320.0: 'Mainly conifers', 400.0: 'New cut',
    401.0: 'Open deciduous', 402.0: 'Open conifers', 403.0: 'Open mixed',
    'Forest': 'Forest'
}

# TFV to group mapping: Pure deciduous, Pure conifers, Mixed deciduous, Mixed conifers
# Fixed order for group bar charts - always show all 4 categories
TFV_GROUP_ORDER = ['Pure deciduous', 'Pure conifers', 'Mixed deciduous', 'Mixed conifers']

# Same palette as Fig_age_distribution.py (dominant category / growth curves)
TFV_GROUP_COLORS = {
    'Pure deciduous': 'forestgreen',
    'Pure conifers': 'mediumvioletred',
    'Mixed deciduous': '#1565C0',
    'Mixed conifers': '#E65100',
}
# SI TFV figures: horizontal (TFV on y, values on x), Fig_age_distribution S11 style
_SI_FIG_HEIGHT = 9.0
_SI_PANEL_WIDTH = 2.9
_SI_DOT_MARKERSIZE = 5
_SI_ERROR_CAPSIZE = 0
_SI_ERROR_LW = 0.9
_SI_YLABEL_FONTSIZE = 11
_SI_TICK_LABELSIZE = 11
_SI_PANEL_LABEL_FONTSIZE = 14
_SI_LEGEND_FONTSIZE = 11
_SI_CLIP_ANNOT_FONTSIZE = 8
_SI_YTICK_LABELSIZE = 9
_SI_LEGEND_MARKERSIZE = 7
_SI_LEGEND_ELEMENTS = [
    Line2D([0], [0], marker=_HARVEST_MARKER, linestyle='None', markerfacecolor='gray', markeredgecolor='gray',
           markersize=_SI_LEGEND_MARKERSIZE, alpha=_DOT_MARKER_ALPHA, label='Harvest'),
    Line2D([0], [0], marker=_NATURAL_MARKER, linestyle='None', markerfacecolor='gray', markeredgecolor='gray',
           markersize=_SI_LEGEND_MARKERSIZE, alpha=_DOT_MARKER_ALPHA, label='Natural'),
]

dict_group_tfvs = {
    0.0: 'Other', 1.0: 'Pure deciduous', 6.0: 'Pure deciduous', 9.0: 'Pure deciduous',
    10.0: 'Pure deciduous', 14.0: 'Pure deciduous', 19.0: 'Pure deciduous',
    49.0: 'Pure deciduous', 100.0: 'Mixed deciduous', 111.0: 'Mixed deciduous',
    51.0: 'Pure conifers', 52.0: 'Pure conifers', 53.0: 'Pure conifers', 57.0: 'Pure conifers',
    58.0: 'Pure conifers', 81.0: 'Pure conifers', 80.0: 'Mixed conifers',
    61.0: 'Pure conifers', 63.0: 'Pure conifers', 64.0: 'Pure conifers',
    91.0: 'Pure conifers', 90.0: 'Mixed conifers',
    200.0: 'Mixed conifers', 222.0: 'Mixed conifers',
    310.0: 'Mixed deciduous', 320.0: 'Mixed conifers', 400.0: 'Other',
    401.0: 'Mixed deciduous', 402.0: 'Mixed conifers', 403.0: 'Mixed deciduous',
}

AGBD_LOSS_ERROR_COLUMN = f'{AGBD_LOSS_COLUMN}_error'
RELATIVE_AGBD_LOSS_ERROR_COLUMN = f'{RELATIVE_AGBD_LOSS_COLUMN}_error'

# Relative trend at every aggregated scale: 100 × mean(slope) / mean(2020 level).
RATIO_OF_MEANS_SPECS = {
    'd_area_evolution_perc': (
        'slope_pp', 'slope_pp_err', 'd_area_2020_perc', 'd_area_2020_error_perc',
        'd_area_level_slope_cov',
    ),
    'mean_patch_size_evolution_perc': (
        'slope_patch_ha', 'slope_patch_ha_err',
        'mean_patch_size_2020', 'mean_patch_size_2020_error',
        'patch_level_slope_cov',
    ),
}

BAR_LEGEND_ELEMENTS = [
    Line2D([0], [0], marker=_HARVEST_MARKER, linestyle='None', markerfacecolor='gray', markeredgecolor='black',
           markersize=_LEGEND_MARKERSIZE, alpha=_DOT_MARKER_ALPHA, label='Harvest'),
    Line2D([0], [0], marker=_NATURAL_MARKER, linestyle='None', markerfacecolor='gray', markeredgecolor='black',
           markersize=_LEGEND_MARKERSIZE, alpha=_DOT_MARKER_ALPHA, label='Natural'),
]
