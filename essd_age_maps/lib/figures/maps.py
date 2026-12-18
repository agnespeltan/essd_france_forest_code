"""Map figures: stand, biomass and their gap at ~5 km with 30 m zooms (fig_age_maps), std maps and std by age
(fig_age_std). Reads the cache of lib/figures/rasters.py and, for the zooms, the 30 m rasters."""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.patches import Rectangle
from rasterio.windows import Window

from lib import products
from lib.figures.common import COLORS, FILL, FS_T, LABEL, age_cmap, inset_cbar, panel, save, settings

GAP_MAX, SD_MAX = 60, 60


def _grid(c):
    b = int(c["block_px"])
    tr = c["transform"]
    nbr, nbc = c["n_forest"].shape
    x0, y0, px = tr[2], tr[5], tr[0]
    ext = [x0, x0 + nbc * b * px, y0 - nbr * b * px, y0]
    return b, px, x0, y0, ext


def _base(ax, shapes):
    france, greco = shapes
    france.plot(ax=ax, color="white", edgecolor="none", zorder=1)
    greco.plot(ax=ax, facecolor="none", edgecolor="black", linewidth=0.5, zorder=3)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_aspect("equal")


def _masked(c, key, cfg):
    v = c[key].astype(float)
    return np.ma.masked_where((c["n_forest"] < int(settings(cfg)["min_forest_px"])) | (v < 0), v)


def _age_scale(c, cfg):
    vmax = max(160.0, float(max(_masked(c, f"med_{m}", cfg).max() for m in ("stand", "biomass"))))
    cmap, cbar_cmap, bounds = age_cmap(vmax)
    return cmap, cbar_cmap, bounds, mpl.colors.Normalize(0, vmax, clip=True)


def _age_cbar(ax, cbar_cmap, bounds):
    inset_cbar(ax, mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=cbar_cmap), "Age",
               np.linspace(0, 1, 6), [f"{int(b)} yrs" for b in bounds])


def zoom_windows(cfg, c):
    """Two 30 m windows (row0, col0): 1 the block with the most known-age pixels inside older forest (stand median
    ≥ 40 yr, ≥ 10 % known-age pixels), 2 the block with the largest stand − biomass gap in old forest (stand median
    ≥ 80 yr); both among blocks ≥ 60 % forest. Or article_figures.zooms: [[row0, col0], [row0, col0]]."""
    s = settings(cfg)
    zp = int(s["zoom_px"])
    if s["zooms"] != "auto":
        return [tuple(map(int, z)) for z in s["zooms"]]
    b = int(c["block_px"])
    dense = c["n_forest"] >= 0.6 * b * b
    share = c["n_known"] / np.maximum(c["n_forest"], 1)
    cuts = np.where(dense & (c["med_stand"] >= 40) & (share >= 0.1), c["n_known"], -1)
    gap = np.where(dense & (c["med_stand"] >= 80) & (c["med_biomass"] >= 0),
                   c["med_stand"].astype(int) - c["med_biomass"], -999)
    out = []
    for score in (cuts, gap):
        r, k = np.unravel_index(np.argmax(score), score.shape)
        out.append((int(r * b + b // 2 - zp // 2), int(k * b + b // 2 - zp // 2)))
    return out


def fig_maps(cfg, c, shapes):
    s = settings(cfg)
    b, px, x0, y0, ext = _grid(c)
    zp = int(s["zoom_px"])
    zooms = zoom_windows(cfg, c)
    cmap, cbar_cmap, bounds, norm = _age_scale(c, cfg)
    fig = plt.figure(figsize=(16, 9.6))
    gs = fig.add_gridspec(2, 12, height_ratios=[1.3, 1], hspace=0.02, wspace=0.5)
    top = [fig.add_subplot(gs[0, 4 * i:4 * i + 4]) for i in range(3)]
    bot = [fig.add_subplot(gs[1, 3 * i:3 * i + 3]) for i in range(4)]
    kw = dict(extent=ext, origin="upper", interpolation="none", zorder=2)
    for ax, m, letter in zip(top[:2], ("stand", "biomass"), "ab"):
        _base(ax, shapes)
        ax.imshow(_masked(c, f"med_{m}", cfg), cmap=cmap, norm=norm, **kw)
        panel(ax, letter, LABEL[m], x=0.0, y=1.06)
        _age_cbar(ax, cbar_cmap, bounds)
    gap = np.ma.masked_where(np.ma.getmaskarray(_masked(c, "med_stand", cfg))
                             | np.ma.getmaskarray(_masked(c, "med_biomass", cfg)),
                             c["med_stand"].astype(float) - c["med_biomass"])
    _base(top[2], shapes)
    spec = plt.cm.Spectral.copy()
    spec.set_bad((0, 0, 0, 0))
    img = top[2].imshow(gap, cmap=spec, vmin=-GAP_MAX, vmax=GAP_MAX, **kw)
    panel(top[2], "c", "Stand age − biomass age", x=0.0, y=1.06)
    inset_cbar(top[2], img, "yrs", [-60, -30, 0, 30, 60])
    for i, (r0, c0) in enumerate(zooms, 1):
        xa, ya = x0 + c0 * px, y0 - (r0 + zp) * px
        top[0].add_patch(Rectangle((xa, ya), zp * px, zp * px, fill=False, ec="black", lw=1.4, zorder=4))
        top[0].text(xa - zp * px * 0.6, ya + zp * px * 0.5, str(i), fontsize=FS_T, fontweight="bold", ha="right",
                    va="center", zorder=4)
    labels = iter("defg")
    for zi, (r0, c0) in enumerate(zooms, 1):
        for m in ("stand", "biomass"):
            ax = bot.pop(0)
            with rasterio.open(products.path(cfg, m, create=False)) as f:
                a = f.read(1, window=Window(c0, r0, zp, zp)).astype(float)
            ax.imshow(np.ma.masked_less(a, 0), cmap=cmap, norm=norm, interpolation="none")
            ax.set_xticks([])
            ax.set_yticks([])
            panel(ax, next(labels), f"Box {zi}, {LABEL[m].lower()} (30 m)", x=-0.06, y=1.10)
            ax.text(1.0, -0.02, f"{zp * px / 1000:.0f} km × {zp * px / 1000:.0f} km", transform=ax.transAxes,
                    ha="right", va="top", fontsize=9)
    save(fig, cfg, "fig_age_maps")
    plt.close(fig)
    return zooms


def _sd_by_age(joint, edges):
    """Median, P10, P90 of the std per age class from the joint histogram age × std."""
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        h = joint[lo:hi].sum(0)
        c = np.cumsum(h)
        if c[-1] == 0:
            rows.append((np.nan,) * 3)
            continue
        rows.append(tuple(np.searchsorted(c, q * c[-1]) for q in (0.5, 0.1, 0.9)))
    return np.array(rows, float)


def fig_std(cfg, c, shapes):
    b, px, x0, y0, ext = _grid(c)
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1.3, 1.3, 1], wspace=0.15))
    kw = dict(extent=ext, origin="upper", interpolation="none", zorder=2)
    vir = plt.cm.viridis.copy()
    vir.set_bad((0, 0, 0, 0))
    for ax, m, letter in zip(axs[:2], ("stand", "biomass"), "ab"):
        _base(ax, shapes)
        im = ax.imshow(_masked(c, f"medsd_{m}", cfg), cmap=vir, vmin=0, vmax=SD_MAX, **kw)
        panel(ax, letter, f"{LABEL[m]}, std", x=0.0, y=1.06)
        inset_cbar(ax, im, "Std (yrs)", [0, 20, 40, 60])
    ax = axs[2]
    edges = list(range(0, 210, 10))
    mid = np.array(edges[:-1]) + 5
    for m in ("stand", "biomass"):
        t = _sd_by_age(c[f"joint_{m}"], edges)
        ax.fill_between(mid, t[:, 1], t[:, 2], color=FILL[m], alpha=0.3, lw=0)
        ax.plot(mid, t[:, 0], color=COLORS[m], lw=1.8, label=LABEL[m])
    ax.set_xlim(0, 200)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Std (years)")
    ax.legend(loc="upper left")
    ax.set_box_aspect(1)
    panel(ax, "c", "Std by age (median, P10–P90)")
    save(fig, cfg, "fig_age_std")
    plt.close(fig)


def shapes(cfg, c):
    """France outline and GRECO polygons in the raster CRS."""
    crs = str(c["crs"])
    greco = Path(cfg["greco_shapefile"]).expanduser()
    france = Path(settings(cfg).get("france_shapefile") or greco.parent / "France.shp").expanduser()
    return gpd.read_file(france).to_crs(crs), gpd.read_file(greco).to_crs(crs)


def run(cfg, c, shapes):
    zooms = fig_maps(cfg, c, shapes)
    fig_std(cfg, c, shapes)
    return zooms
