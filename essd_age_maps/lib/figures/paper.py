"""Figure 3 and Figures S3–S5 in the layout of the first ESSD version, for the two published maps.

Figure_3_forest_age_map            a France: area per year of age, stand, biomass and NFI; b stand and c biomass at ~5 km;
                                   d age per composition class × region (stand bars and bubbles, biomass median)
Figure_SI3_age_uncertainty         a stand and b biomass relative std (median std / median age per block); c stand − biomass
Figure_SI4_age_kde_by_species      area per year of age per species: stand, biomass, NFI
Figure_SI5_age_kde_by_greco        same per GRECO

Curves as in the first version: map histograms (1 yr) smoothed with a 5-yr Gaussian kernel, bands the envelope of
the curves of max(age − std, 0), age and age + std; NFI curves a Gaussian kernel (France 10 yr on the 20 IGN
classes, groups 20 yr on the 10-yr classes, 60+ at 80 yr) on the IGN areas, band ± the 95 % CI. Map blocks are
shown where forest covers ≥ article_figures.min_forest_share (10 %) of the block.
"""

from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d

from lib.figures.common import COLORS, FILL, FS_O, LABEL, NFI_C, age_cmap, inset_cbar, panel, save, settings
from lib.figures.maps import _base, _grid
from lib.validation import compare, ign

MAPS = ("stand", "biomass")
PX_MHA = 0.09 / 1e6
GRID = np.arange(0, 201)
GRECO_GROUPS = {"A": "Oceanic", "B": "Oceanic", "C": "Oceanic", "F": "Oceanic", "D": "Mountainous",
                "E": "Mountainous", "G": "Mountainous", "H": "Mountainous", "I": "Mountainous",
                "J": "Mediterranean", "K": "Mediterranean"}
GRECO_GROUP_COLORS = {"Oceanic": "darkturquoise", "Mountainous": "peru", "Mediterranean": "mediumorchid"}
GRECO_DX = {"Oceanic": -0.24, "Mountainous": 0.0, "Mediterranean": 0.24}
TYPES = ["Pure deciduous", "Mixed deciduous", "Pure conifers", "Mixed conifers"]  # TFV_GROUP 0..3
SPECIES = [("Deciduous oak", ["Chênes pédonculé, rouvre et pubescent"], [1]),
           ("Beech", ["Hêtre"], [9]), ("Chestnut", ["Châtaignier"], [10]),
           ("Maritime pine", ["Pin maritime"], [51]), ("Scots pine", ["Pin sylvestre"], [52]),
           ("Douglas", ["Douglas"], [64]), ("Fir & spruce", ["Sapin pectiné", "Epicéa commun"], [61]),
           ("Other deciduous", ["Autres feuillus", "Charme", "Frêne"], [100, 49, 6, 14, 19, 111, 310, 401, 403]),
           ("Other conifers", ["Autres résineux"], [200, 81, 91, 53, 57, 58, 63, 80, 90, 222, 320, 402])]


# ---------------------------------------------------------------- curves
def map_curves(h3):
    """(3, NA) histograms (age − std, age, age + std) in pixels → (lo, mid, hi) Mha yr⁻¹ on GRID and the map
    area (Mha, all ages)."""
    k = [gaussian_filter1d(h.astype(float) * PX_MHA, 5.0, mode="constant")[:len(GRID)] for h in h3]
    st = np.stack(k)
    return st.min(0), k[1], st.max(0), float(h3[1].sum()) * PX_MHA


def nfi_curves(age, area_kha, ci_kha, bw):
    K = np.exp(-0.5 * ((GRID[:, None] - np.asarray(age)[None, :]) / bw) ** 2) / (bw * np.sqrt(2 * np.pi))
    y = K @ (np.asarray(area_kha) / 1e3)
    s = np.sqrt(K ** 2 @ (np.asarray(ci_kha) / 1e3) ** 2)
    return np.maximum(0, y - s), y, y + s


def _draw(ax, curves, nfi):
    for m, (lo, mid, hi, _) in curves.items():
        ax.fill_between(GRID, lo, hi, color=FILL[m], alpha=0.25, lw=0, zorder=1)
        ax.plot(GRID, mid, color=COLORS[m], lw=1.4, zorder=2)
    if nfi is not None:
        lo, mid, hi = nfi
        ax.fill_between(GRID, lo, hi, color=NFI_C, alpha=0.18, lw=0, zorder=1)
        ax.plot(GRID, mid, color=NFI_C, lw=1.4, zorder=2)
    ax.set_xlim(0, 200)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_ylim(bottom=0)


def _handles():
    return [Line2D([0], [0], color=COLORS[m], lw=1.4, label=LABEL[m]) for m in MAPS] + \
        [Line2D([0], [0], color=NFI_C, lw=1.4, label="NFI")]


def _area(v):
    """Map area (Mha) of map_curves output, or the NFI area: the kernel curve summed over the 1-yr grid."""
    return v[3] if len(v) == 4 else float(v[1].sum())


def _group_hist(c, k, greco=None, codes=None):
    """(3, NA) histograms of map k summed over GRECO indices and TFV code indices (None = all)."""
    g = c["groups"][k]
    if greco is not None:
        g = g[:, greco]
    else:
        g = g.sum(1, keepdims=True)
    if codes is not None:
        g = g[:, :, codes]
    return g.sum((1, 2))


# ---------------------------------------------------------------- Figure 3
def _quantiles(h):
    c = np.cumsum(h)
    return [int(np.searchsorted(c, q * c[-1])) for q in (0.25, 0.5, 0.75)], c[-1] * PX_MHA


def _bubbles(ax, c, show_legend=True):
    gids = [str(g) for g in c["gids"]]
    codes = c["codes"].tolist()
    from lib.curves import TFV_GROUP
    tidx = {t: [codes.index(cd) for cd, g in TFV_GROUP.items() if g == i] for i, t in enumerate(TYPES)}
    order = TYPES[::-1]
    rows = []
    for t in TYPES:
        for reg in GRECO_DX:
            gi = [gids.index(g) for g, r in GRECO_GROUPS.items() if r == reg and g in gids]
            hk = {m: c["groups"][k, 1][gi][:, tidx[t]].sum((0, 1)) for k, m in enumerate(MAPS)}
            rows.append((t, reg, _quantiles(hk["stand"]), _quantiles(hk["biomass"])[0][1]))
    amax = max(r[2][1] for r in rows)
    bubble = lambda a: 50.0 + 1000.0 * (a / amax) ** 0.7  # noqa: E731
    for t, reg, ((q25, q50, q75), area), h50 in rows:
        y = order.index(t) + GRECO_DX[reg]
        col = GRECO_GROUP_COLORS[reg]
        ax.plot([q25, q75], [y, y], color=col, lw=2.4, zorder=2)
        ax.scatter(q50, y, s=bubble(area), c=col, alpha=0.55, edgecolors="none", zorder=3)
        ax.scatter(h50, y, s=40, marker="D", facecolor="white", edgecolor=COLORS["biomass"], lw=1.4, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([t.replace(" ", "\n", 1) for t in order])
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlim(0, 175)
    ax.set_xticks([0, 50, 100, 150])
    ax.set_xlabel("Age (years)")
    if show_legend:
        kw = dict(fontsize=FS_O - 1, title_fontsize=FS_O - 1)
        area_h = [Line2D([0], [0], marker="o", color="w", markerfacecolor="0.6", markeredgecolor="none",
                         markersize=np.sqrt(bubble(a)) / 3.0, alpha=0.55, label=f"{a:g} Mha") for a in (0.3, 1, 3)]
        reg_h = [Line2D([0], [0], color=GRECO_GROUP_COLORS[g], lw=2.4, label=g) for g in GRECO_DX]
        reg_h.append(Line2D([0], [0], marker="D", ls="none", markerfacecolor="white", markeredgecolor=COLORS["biomass"],
                            markeredgewidth=1.4, label="Biomass age, median"))
        l1 = ax.legend(handles=area_h, title="Area (stand age)", loc="upper left", bbox_to_anchor=(1.02, 1.0),
                       borderaxespad=0, **kw)
        ax.add_artist(l1)
        ax.legend(handles=reg_h, title="Region", loc="lower left", bbox_to_anchor=(1.02, 0.0), borderaxespad=0, **kw)


def _block_map(ax, c, v, cfg, cmap, norm, shapes):
    """Block values v (NaN = none) where forest covers ≥ min_forest_share of the block."""
    b, px, x0, y0, ext = _grid(c)
    share = c["n_forest"] / float(b * b)
    m = np.ma.masked_where((share < float(settings(cfg)["min_forest_share"])) | ~np.isfinite(v), v)
    _base(ax, shapes)
    return ax.imshow(m, cmap=cmap, norm=norm, extent=ext, origin="upper", interpolation="none", zorder=2)


def _med(c, key):
    v = c[key].astype(float)
    return np.where(v >= 0, v, np.nan)


def figure3(cfg, c, shapes):
    nat = ign.national(compare.settings(cfg)["ign_national"])
    E = list(nat["edges"]) + [280]
    nfi = nfi_curves((np.array(E[:-1]) + np.array(E[1:])) / 2, nat["area"], nat["ci"], 10.0)
    curves = {m: map_curves(_group_hist(c, k)) for k, m in enumerate(MAPS)}
    fig = plt.figure(figsize=(22, 4.8))
    gs = fig.add_gridspec(1, 4, wspace=0.5)
    ax = fig.add_subplot(gs[0, 0])
    _draw(ax, curves, nfi)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel(r"Area (Mha yr$^{-1}$)")
    ax.legend(handles=_handles(), loc="upper right")
    ax.set_box_aspect(1)
    panel(ax, "a", x=-0.25, y=1.08)
    vmax = 300.0
    cmap, cbar_cmap, bounds = age_cmap(vmax)
    norm = mpl.colors.Normalize(0, vmax, clip=True)
    for i, (m, letter) in enumerate(zip(MAPS, "bc")):
        bx = fig.add_subplot(gs[0, 1 + i])
        _block_map(bx, c, _med(c, f"med_{m}"), cfg, cmap, norm, shapes)
        inset_cbar(bx, mpl.cm.ScalarMappable(norm=mpl.colors.Normalize(0, 1), cmap=cbar_cmap), "Age",
                   np.linspace(0, 1, 6), [f"{int(v)}{'+' if v == vmax else ''} yrs" for v in bounds])
        bx.set_anchor("C")
        panel(bx, letter, LABEL[m], x=-0.05, y=1.08)
    cx = fig.add_subplot(gs[0, 3])
    _bubbles(cx, c)
    cx.set_box_aspect(1)
    panel(cx, "d", x=-0.38, y=1.08)
    save(fig, cfg, "Figure_3_forest_age_map")
    plt.close(fig)
    return {m: _area(v) for m, v in curves.items()} | {"NFI": float(nat["area"].sum()) / 1e3}


# ---------------------------------------------------------------- Figure S3
def figure_si3(cfg, c, shapes):
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(wspace=0.08))
    vir = plt.cm.viridis.copy()
    vir.set_bad((0, 0, 0, 0))
    for ax, m, letter in zip(axs[:2], MAPS, "ab"):
        a, sd = _med(c, f"med_{m}"), _med(c, f"medsd_{m}")
        with np.errstate(invalid="ignore", divide="ignore"):
            rel = np.where(a > 0, 100.0 * sd / a, np.nan)
        im = _block_map(ax, c, rel, cfg, vir, mpl.colors.Normalize(0, 100), shapes)
        inset_cbar(ax, im, "std / age", [0, 50, 100], ["0%", "50%", "100%"])
        panel(ax, letter, x=0.0, y=1.06)
    spec = plt.cm.Spectral.copy()
    spec.set_bad((0, 0, 0, 0))
    im = _block_map(axs[2], c, _med(c, "med_stand") - _med(c, "med_biomass"), cfg, spec, mpl.colors.Normalize(-60, 60),
                    shapes)
    inset_cbar(axs[2], im, "Stand − biomass", [-60, -30, 0, 30, 60], ["−60 yr", "−30", "0", "+30", "+60 yr"])
    panel(axs[2], "c", x=0.0, y=1.06)
    save(fig, cfg, "Figure_SI3_age_uncertainty")
    plt.close(fig)


# ---------------------------------------------------------------- Figures S4, S5
def _small_multiples(cfg, panels, name):
    n = len(panels)
    ncols = 4
    nrows = -(-n // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.6 * nrows), squeeze=False)
    for ax, (ttl, curves, nfi, nfi_area) in zip(axes.flat, panels):
        _draw(ax, curves, nfi)
        ax.set_title(ttl, fontsize=9, pad=2)
        bits = ([f"NFI={nfi_area:.2f}"] if nfi is not None else []) + \
            [f"{LABEL.get(m, m).split()[0]}={_area(v):.2f}" for m, v in curves.items()]
        ax.text(0.98, 0.95, "  ".join(bits) + " Mha", transform=ax.transAxes, ha="right", va="top", fontsize=7,
                color="0.25")
        ax.tick_params(labelsize=8)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for i, ax in enumerate(axes.flat[:n]):
        if i % ncols == 0:
            ax.set_ylabel(r"Area (Mha yr$^{-1}$)", fontsize=8)
        if i >= n - ncols:
            ax.set_xlabel("Age (years)", fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.legend(handles=_handles(), loc="lower center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.95))
    save(fig, cfg, name)
    plt.close(fig)


def figure_si4(cfg, c):
    sp = ign.species_area(compare.settings(cfg)["ign_species"])
    codes = c["codes"].tolist()
    panels = []
    for label, ess, tfvs in SPECIES:
        idx = [codes.index(t) for t in tfvs if t in codes]
        curves = {m: map_curves(_group_hist(c, k, codes=idx)) for k, m in enumerate(MAPS)}
        s = sp[sp.key.isin(ess)].groupby("age").agg(area=("area", "sum"), ci=("ci", lambda x: np.sqrt((x ** 2).sum())))
        nfi = nfi_curves(s.index, s.area, s.ci, 20.0) if len(s) else None
        panels.append((label, curves, nfi, float(s.area.sum()) / 1e3))
    _small_multiples(cfg, panels, "Figure_SI4_age_kde_by_species")


def figure_si5(cfg, c):
    gr = ign.greco_area(compare.settings(cfg)["ign_greco"])
    gids = [str(g) for g in c["gids"]]
    panels = []
    for gi, g in enumerate(gids):
        curves = {m: map_curves(_group_hist(c, k, greco=[gi])) for k, m in enumerate(MAPS)}
        s = gr[gr.key == g]
        nfi = nfi_curves(s.age, s.area, s.ci, 20.0) if len(s) else None
        name = s.name.iloc[0] if len(s) else ""
        panels.append((f"{g}: {name}", curves, nfi, float(s.area.sum()) / 1e3))
    _small_multiples(cfg, panels, "Figure_SI5_age_kde_by_greco")


def run(cfg, c, shapes):
    areas = figure3(cfg, c, shapes)
    print("Figure 3a areas (Mha): " + ", ".join(f"{k} {v:.2f}" for k, v in areas.items()))
    figure_si3(cfg, c, shapes)
    figure_si4(cfg, c)
    figure_si5(cfg, c)
