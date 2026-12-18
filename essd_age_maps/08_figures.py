#!/usr/bin/env python3
"""Article figures of the age maps (lib/figures/).

Main text: fig_age_maps (stand, biomass and stand − biomass at ~5 km, 30 m zooms), fig_age_vs_ign (IGN aggregated age
classes), fig_age_vs_nfi_plots (NFI plot extraction), fig_age_std (std maps, std by age).
Supplement: figSI_age_sensitivity, figSI_age_vs_nfi_plots_all.

Needs steps 02–07 (07's age_hist.npz for the IGN figures). The NFI plot figures need the user's plot extraction
(article_figures.nfi_extraction: plot id, NFI age, map values; no coordinates) and are skipped without it.
Figures in article_figures.out_dir (absolute, or under output_dir); figures_cache.npz in article_figures.cache_dir (one pass over the
published rasters, ~30 s; --reuse skips it).

  python3 08_figures.py
  python3 08_figures.py --reuse --only validation
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.cli import parser  # noqa: E402
from lib.config import load_config  # noqa: E402
from lib.figures import maps, paper, rasters, validation  # noqa: E402


def main() -> None:
    p = parser(__doc__, window=False)
    p.add_argument("--reuse", action="store_true", help="reuse figures_cache.npz (no pass over the rasters)")
    p.add_argument("--only", choices=("maps", "validation"), help="one group of figures")
    a = p.parse_args()
    cfg = load_config(a.config)
    if a.only != "validation":
        if not a.reuse:
            rasters.build(cfg)
        c = rasters.load(cfg)
        shp = maps.shapes(cfg, c)
        paper.run(cfg, c, shp)
        maps.run(cfg, c, shp)
    if a.only != "maps":
        validation.run(cfg)


if __name__ == "__main__":
    main()
