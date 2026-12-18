"""Settings, output folder and the style of the article figures (step 08).

Style of the first ESSD version (Figure 3, SI3–SI6): matplotlib boxed axes, bold panel letters outside the
top-left corner, plain titles, fonts 11–12; age maps on the purple–blue–green–gold–red age scale with a vertical
inset colour bar, white France and black GRECO borders; uncertainty maps in viridis, differences in Spectral;
lines: our map blue, NFI green (with a band), the second map red.

Main text: fig_age_maps (stand, biomass and their gap at 5 km, with 30 m zooms), fig_age_vs_ign (IGN aggregated
age classes), fig_age_vs_nfi_plots (the user's NFI plot extraction), fig_age_std (std maps and std by age).
Supplement: figSI_age_sensitivity (all six maps against IGN and the NFI plots), figSI_age_vs_nfi_plots_all.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgba  # noqa: E402

from lib.config import output_dir, product_dir, resolve_under  # noqa: E402
from lib import products  # noqa: E402

FS_T, FS_O = 12, 11
NFI_C, NFI_FILL = "#4d9221", "#b8e186"
COLORS = {"stand": "#2166ac", "biomass": "#d6604d", "stand_gami": "#92c5de", "species_corrected_gami": "#8073ac", "species_corrected_gami_known": "#542788",
          "biomass_qcell": "#f4a582", "biomass_q1": "#8c510a"}
FILL = {"stand": "#4393c3", "biomass": "#f4a582"}
LABEL = products.TITLE
plt.rcParams.update({"font.size": FS_O, "axes.titlesize": FS_O, "axes.labelsize": FS_O, "xtick.labelsize": FS_O - 1,
                     "ytick.labelsize": FS_O - 1, "legend.fontsize": FS_O - 1, "legend.frameon": False})


def settings(cfg) -> dict:
    s = dict(out_dir="Age_map_figures", cache_dir="Age_map_figures", nfi_extraction="Age_maps_for_NFI/extractions_IFN.csv", block_px=167,
             min_forest_px=200, min_forest_share=0.1, zooms="auto", zoom_px=334, dpi=300)
    s.update(cfg.get("article_figures") or {})
    return s


def out_dir(cfg) -> Path:
    return product_dir(cfg, settings(cfg)["out_dir"])


def cache_dir(cfg) -> Path:
    """Folder of figures_cache.npz (kept with the data, out of the figure folder)."""
    return product_dir(cfg, settings(cfg)["cache_dir"])


def nfi_path(cfg) -> Path | None:
    """The user's plot extraction (plot id, NFI age, map values; no coordinates), or None if not configured."""
    p = settings(cfg).get("nfi_extraction")
    return resolve_under(output_dir(cfg), p) if p else None


def panel(ax, letter, text="", x=-0.14, y=1.10):
    """Bold panel letter outside the top-left corner, plain centred title."""
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", va="top", ha="left")
    if text:
        ax.set_title(text, fontsize=FS_O, pad=4)


def age_cmap(vmax: float):
    """Age scale of the first version: five hues (lighter → darker) over 0–30–50–80–150–vmax yr. Returns the
    map colour map (linear in age) and the colour-bar map (five equal segments, ticks at the breaks)."""
    def shade(color, amount):
        c = np.array(to_rgba(color))
        c = 1 - (1 - c) * (1 - amount) if amount > 0 else c * (1 + amount)
        c[3] = 1
        return np.clip(c, 0, 1)

    colors = [shade(c, a) for c in ("mediumpurple", "skyblue", "yellowgreen", "gold", "indianred")
              for a in (0.5, 0, -0.5)]
    bounds = [0, 30, 50, 80, 150, vmax]
    pos = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        pos += [lo / vmax, (lo + hi) / 2 / vmax, hi / vmax]
    pos[-1] = 1.0
    cmap = LinearSegmentedColormap.from_list("age", list(zip(pos, colors)))
    cmap.set_bad((0, 0, 0, 0))
    cbar = LinearSegmentedColormap.from_list("age_cbar", list(zip([i * 0.2 + j * 0.1 for i in range(5)
                                                                    for j in (0, 1, 2)], colors)))
    return cmap, cbar, bounds


def inset_cbar(ax, mappable, title, ticks=None, labels=None, rect=(0.9, 0.3, 0.03, 0.55)):
    cax = ax.inset_axes(list(rect))
    cb = plt.colorbar(mappable, cax=cax, orientation="vertical", ticks=ticks)
    if labels is not None:
        cb.ax.set_yticklabels(labels)
    cb.ax.tick_params(labelsize=FS_O - 1)
    cb.ax.set_title(title, fontsize=FS_O, pad=6)
    return cb


def save(fig, cfg, name):
    p = out_dir(cfg) / f"{name}.png"
    fig.savefig(p, dpi=int(settings(cfg)["dpi"]), bbox_inches="tight", facecolor="white")
    print(f"wrote {p}")
    return p
