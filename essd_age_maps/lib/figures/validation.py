"""Validation figures: IGN aggregated age classes (fig_age_vs_ign, from step 07's cache) and the NFI plot
extraction (fig_age_vs_nfi_plots, figSI_age_vs_nfi_plots_all), and the sensitivity summary (figSI_age_sensitivity).

The NFI plot extraction is made by the user from the NFI plots (plot id, NFI age of the dominant trees, the map
values at the plot; no coordinates): this code reads only that table. Plots without a map age or with NFI age 0
(no age measured) are left out; a std read as missing where the map has an age is a std of 0 (the extraction
reads 0 as missing).
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from scipy.ndimage import gaussian_filter1d
from scipy.stats import norm

from lib import products
from lib.config import product_dir
from lib.figures.common import COLORS, LABEL, NFI_C, panel, nfi_path, save
from lib.validation import compare

MAIN = products.MAIN
EDGES = [0, 20, 40, 60, 80, 100, 150, 1000]
LABELS = ["<20", "20–39", "40–59", "60–79", "80–99", "100–149", "150+"]
MARK = {"stand": "o", "biomass": "^"}
# NFI species groups of the plot's main species (extraction column esspreg16)
SPECIES_GROUPS = {"F1": "Pedunculate oak", "F2": "Sessile oak", "F3": "Pubescent oak", "F4": "Beech",
                  "F5": "Chestnut", "F6": "Hornbeam", "F7": "Ash", "F8": "Other broadleaves", "R1": "Maritime pine",
                  "R2": "Scots pine", "R3": "Silver fir", "R4": "Norway spruce", "R5": "Douglas fir",
                  "R6": "Other conifers"}
PX_MHA = 0.09 / 1e6  # one 30 m pixel in Mha
NFI_BW, MAP_BW = 10.0, 5.0  # KDE bandwidths of the first version (yr)


# ---------------------------------------------------------------- IGN aggregated tables
def _nfi_curve(nat, grid):
    """Gaussian KDE (bandwidth 10 yr) of the IGN class areas at the class midpoints, with the 95 % CI as a band
    (Mha yr⁻¹; IGN areas in kha)."""
    E = list(nat["edges"]) + [280]
    mid = (np.array(E[:-1]) + np.array(E[1:])) / 2
    K = np.exp(-0.5 * ((grid[:, None] - mid[None, :]) / NFI_BW) ** 2) / (NFI_BW * np.sqrt(2 * np.pi))
    y = K @ (nat["area"] / 1e3)
    s = np.sqrt(K ** 2 @ (nat["ci"] / 1e3) ** 2)
    return np.maximum(0, y - s), y, y + s


def fig_ign(cfg):
    d = product_dir(cfg, compare.settings(cfg)["out_dir"])
    T = compare.tables(cfg, d)
    nat, t_g, t_t, gids, z = T["nat"], T["t_g"], T["t_t"], T["gids"], T["z"]
    maps = [str(m) for m in z["maps"]]
    fig, axs = plt.subplots(1, 3, figsize=(16, 5), gridspec_kw=dict(wspace=0.45))
    ax = axs[0]
    grid = np.arange(0, 221)
    lo, y, hi = _nfi_curve(nat, grid)
    ax.fill_between(grid, lo, hi, color=NFI_C, alpha=0.18, lw=0)
    ax.plot(grid, y, color=NFI_C, lw=1.4, label="NFI")
    for m in MAIN:
        h = z["hist"][maps.index(m)].sum((0, 1)).astype(float) * PX_MHA
        ax.plot(grid, gaussian_filter1d(h, MAP_BW)[:len(grid)], color=COLORS[m], lw=1.4, label=LABEL[m])
    ax.set_xlim(0, 200)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Age (years)")
    ax.set_ylabel(r"Area (Mha yr$^{-1}$)")
    ax.legend(loc="upper right")
    ax.set_box_aspect(1)
    panel(ax, "a", "France")
    bx = axs[1]
    gx = np.arange(len(gids))
    bx.scatter(gx - 0.22, t_g["IGN 60+"], color=NFI_C, marker="s", s=34, label="NFI", zorder=3)
    for m, o in zip(MAIN, (0.0, 0.22)):
        bx.scatter(gx + o, t_g[f"{m} 60+"], color=COLORS[m], marker=MARK[m], s=34, label=LABEL[m], zorder=3)
    bx.set_xticks(gx)
    bx.set_xticklabels(gids)
    bx.set_xlim(-0.6, len(gids) - 0.4)
    bx.set_ylim(0, 100)
    bx.set_xlabel("Ecological region (GRECO)")
    bx.set_ylabel("Area ≥ 60 years (%)")
    bx.legend(loc="upper left", ncol=3)
    bx.set_box_aspect(1)
    panel(bx, "b", "Share ≥ 60 years per region")
    cx = axs[2]
    tt = t_t.iloc[[0, 1] + list(range(6, len(t_t)))]  # broadleaf, conifer, species
    yy = np.arange(len(tt))[::-1]
    cx.scatter(tt["IGN 60+"], yy + 0.22, color=NFI_C, marker="s", s=34, label="NFI", zorder=3)
    for m, o in zip(MAIN, (0.0, -0.22)):
        cx.scatter(tt[f"{m} 60+"], yy + o, color=COLORS[m], marker=MARK[m], s=34, label=LABEL[m], zorder=3)
    cx.axhline(len(tt) - 2.5, color="0.6", lw=0.8)
    cx.set_yticks(yy)
    cx.set_yticklabels(tt.index)
    cx.set_ylim(-0.6, len(tt) - 0.4)
    cx.set_xlim(0, 100)
    cx.set_xlabel("Area ≥ 60 years (%)")
    cx.set_box_aspect(1)
    panel(cx, "c", "Share ≥ 60 years per type", x=-0.42)
    save(fig, cfg, "fig_age_vs_ign")
    plt.close(fig)
    return T


# ---------------------------------------------------------------- NFI plot extraction
def add_known_ages(d, known_sd=1.0):
    """species_corrected_gami_known and species_corrected_gami_known_sd from the extraction's own columns when it has none: the known age ('Known age') with std
    known_sd where there is one, species_corrected_gami and species_corrected_gami_sd elsewhere (the rule of step 02; the same rule gives stand from stand_gami)."""
    if "species_corrected_gami_known" in d or not {"species_corrected_gami", "species_corrected_gami_sd", "Known age"} <= set(d.columns):
        return d
    k = d["Known age"].notna() & (d["Known age"] >= 0)
    return d.assign(species_corrected_gami_known=d["species_corrected_gami"].where(~k, d["Known age"]), species_corrected_gami_known_sd=d["species_corrected_gami_sd"].where(~k, known_sd))


def load_plots(cfg):
    p = nfi_path(cfg)
    if p is None or not p.exists():
        print(f"no NFI plot extraction ({p}): NFI plot figures skipped")
        return None
    d = pd.read_csv(p, index_col=0)
    d = add_known_ages(d.rename(columns=products.from_legacy))  # old map names (A0k, H1k, ...) → new
    d = d[d["stand_gami"].notna() & (d["age_1"] > 0)].copy()
    d.attrs["maps"] = [m for m in products.ALL if m in d and m + "_sd" in d]  # maps in the extraction
    for m in d.attrs["maps"]:
        d[m + "_sd"] = d[m + "_sd"].where(d[m + "_sd"].notna() | d[m].isna(), 0.0)
    return d


def plot_metrics(d):
    y = d["age_1"]
    rows = {}
    for m in d.attrs["maps"]:
        e = d[m] - y
        z = e.abs() / d[m + "_sd"].clip(lower=0.5)
        rows[m] = dict(n=len(e), bias=e.mean(), MAE=e.abs().mean(), RMSE=np.sqrt((e ** 2).mean()),
                       r=np.corrcoef(d[m], y)[0, 1], rho=d[m].rank().corr(y.rank()),
                       within_1sd=(z <= 1).mean() * 100, within_2sd=(z <= 2).mean() * 100)
    return pd.DataFrame(rows).T


def _hexpanel(ax, d, m, lim=250):
    y, x = d["age_1"].to_numpy(), d[m].to_numpy()
    ax.hexbin(y, x, gridsize=40, extent=(0, lim, 0, lim), cmap="Greys", mincnt=1, bins="log", linewidths=0)
    ax.plot([0, lim], [0, lim], color="black", lw=0.8, ls="--")
    bins = np.arange(0, lim + 1, 10)
    idx = np.digitize(y, bins) - 1
    q = np.array([np.percentile(x[idx == i], [25, 50, 75]) if (idx == i).sum() >= 15 else [np.nan] * 3
                  for i in range(len(bins) - 1)])
    ax.fill_between(bins[:-1] + 5, q[:, 0], q[:, 2], color=COLORS[m], alpha=0.25, lw=0)
    ax.plot(bins[:-1] + 5, q[:, 1], color=COLORS[m], lw=1.8)
    e = x - y
    ax.text(0.04, 0.96, f"MAE {np.abs(e).mean():.0f} yrs\nbias {e.mean():+.0f} yrs\nr = {np.corrcoef(x, y)[0, 1]:.2f}",
            transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_box_aspect(1)


def _species_panel(ax, d):
    """Median error (map − NFI) and P25–P75 per NFI species group of the plot's main species (≥ 30 plots)."""
    codes = [c for c in SPECIES_GROUPS if (d["esspreg16"] == c).sum() >= 30]
    x = np.arange(len(codes), dtype=float)
    off = {m: o for m, o in zip(MAIN, (-0.17, 0.17))}
    for m in MAIN:
        e = d[m] - d["age_1"]
        q = np.array([np.percentile(e[d["esspreg16"] == c], [25, 50, 75]) for c in codes])
        ax.vlines(x + off[m], q[:, 0], q[:, 2], color=COLORS[m], lw=1.4)
        ax.plot(x + off[m], q[:, 1], ls="none", marker=MARK[m], ms=5, color=COLORS[m], label=LABEL[m])
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(sum(c.startswith("F") for c in codes) - 0.5, color="0.6", lw=0.6, ls=":")  # broadleaves | conifers
    ax.set_xticks(x)
    ax.set_xticklabels([f"{SPECIES_GROUPS[c]} ({(d['esspreg16'] == c).sum()})" for c in codes], rotation=50, ha="right", rotation_mode="anchor", fontsize=9)
    ax.set_xlim(-0.6, len(codes) - 0.4)
    ax.set_ylabel("Error, map − NFI (years)")


def fig_nfi(cfg, d):
    species = "esspreg16" in d
    fig, axs = plt.subplots(1, 4 + species, figsize=(17 + 4.6 * species, 4.4), gridspec_kw=dict(wspace=0.38))
    for ax, m, letter in zip(axs[:2], MAIN, "ab"):
        _hexpanel(ax, d, m)
        ax.set_xlabel("NFI plot age (years)")
        ax.set_ylabel("Map age at the plot (years)")
        panel(ax, letter, LABEL[m])
    cl = pd.cut(d["age_1"], EDGES, right=False, labels=LABELS)
    ax = axs[2]
    xs = np.arange(len(LABELS))
    for m in MAIN:
        ax.plot(xs, (d[m] - d["age_1"]).groupby(cl, observed=False).median().to_numpy(), color=COLORS[m], lw=1.6,
                marker=MARK[m], ms=5, label=LABEL[m])
    ax.axhline(0, color="black", lw=0.8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo - 0.1 * (hi - lo), hi)  # room for the plot counts
    for x, n in zip(xs, cl.value_counts(sort=False)):
        ax.text(x, 0.02, f"{n}", transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8,
                color="0.3")
    ax.set_xticks(xs)
    ax.set_xticklabels(LABELS, rotation=40, ha="right", rotation_mode="anchor")
    ax.set_xlabel("NFI age class (years)")
    ax.set_ylabel("Median error, map − NFI (years)")
    ax.legend(loc="center left")
    ax.set_box_aspect(1)
    panel(ax, "c", "Error by NFI age")
    ax = axs[3]
    k = np.linspace(0, 3, 61)
    ax.plot(k, (2 * norm.cdf(k) - 1) * 100, color="black", lw=1.2, ls="--", label="calibrated")
    for m in MAIN:
        zz = (d[m] - d["age_1"]).abs().to_numpy() / np.maximum(d[m + "_sd"].to_numpy(), 0.5)
        ax.plot(k, [(zz <= v).mean() * 100 for v in k], color=COLORS[m], lw=1.6, label=LABEL[m])
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 100)
    ax.set_xlabel(r"$k$  (|map − NFI| ≤ $k$ · std)")
    ax.set_ylabel("Plots (%)")
    ax.legend(loc="lower right")
    ax.set_box_aspect(1)
    panel(ax, "d", "Std coverage")
    if species:
        ax = axs[4]
        _species_panel(ax, d)
        ax.set_box_aspect(1)
        panel(ax, "e", "Error by main species")
    save(fig, cfg, "fig_age_vs_nfi_plots")
    plt.close(fig)


def fig_nfi_all(cfg, d):
    maps = d.attrs["maps"]
    nr = -(-len(maps) // 3)
    fig, axs = plt.subplots(nr, 3, figsize=(12, 4.2 * nr), sharex=True, sharey=True, squeeze=False,
                            gridspec_kw=dict(hspace=0.3, wspace=0.12))
    for ax in axs.flat[len(maps):]:
        ax.set_visible(False)
    for ax, m, letter in zip(axs.flat, maps, "abcdefghi"):
        _hexpanel(ax, d, m)
        panel(ax, letter, LABEL[m], x=-0.12)
    for j in range(3):  # x labels on the last visible panel of each column
        col = [ax for ax in axs[:, j] if ax.get_visible()]
        if col:
            col[-1].tick_params(labelbottom=True)
            col[-1].set_xlabel("NFI plot age (years)")
    for ax in axs[:, 0]:
        ax.set_ylabel("Map age at the plot (years)")
    save(fig, cfg, "figSI_age_vs_nfi_plots_all")
    plt.close(fig)


# ---------------------------------------------------------------- sensitivity summary
def fig_sensitivity(cfg, T, met):
    on_ign = [str(m) for m in T["z"]["maps"]]
    maps = [m for m in products.ALL if m in on_ign]
    y = np.arange(len(maps))[::-1]
    if met is not None:
        met = met.reindex(maps)  # NaN (no point) for a map missing from the plot extraction
    n = 4 if met is not None else 1
    fig, axs = plt.subplots(1, n, figsize=(4 * n, 3.8), sharey=True, gridspec_kw=dict(wspace=0.1), squeeze=False)
    axs = axs[0]
    ax = axs[0]
    kinds = (("France", "s", lambda m: T["t_fr"].loc[m, "TVD"]),
             ("GRECO mean", "o", lambda m: T["t_g"][f"{m} TVD"].mean()),
             ("species mean", "^", lambda m: T["t_t"][f"{m} TVD"].iloc[6:].mean()))
    for lab, mk, f in kinds:
        ax.scatter([f(m) for m in maps], y, marker=mk, s=36, color=[COLORS[m] for m in maps], zorder=3)
    ax.legend(handles=[Line2D([0], [0], marker=mk, ls="none", color="0.4", label=lab) for lab, mk, _ in kinds],
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9)
    ax.set_xlim(left=0)
    ax.set_xlabel("TVD vs IGN tables (pp)")
    panel(ax, "a", "IGN age classes", x=-0.25)
    if met is not None:
        for (col, xl, letter, ttl), ax in zip((("MAE", "Mean absolute error (years)", "b", "NFI plots: MAE"),
                                               ("bias", "Mean error, map − NFI (years)", "c", "NFI plots: bias"),
                                               ("rho", "Rank correlation", "d", "NFI plots: ranking")), axs[1:]):
            ax.scatter(met.loc[maps, col], y, s=40, color=[COLORS[m] for m in maps], zorder=3)
            if col == "bias":
                ax.axvline(0, color="black", lw=0.8)
            ax.set_xlabel(xl)
            panel(ax, letter, ttl, x=-0.06)
    axs[0].set_yticks(y)
    axs[0].set_yticklabels([LABEL[m] for m in maps])
    axs[0].set_ylim(-0.6, len(maps) - 0.4)
    for t in axs[0].get_yticklabels():
        if t.get_text() in MAIN:
            t.set_fontweight("bold")
    save(fig, cfg, "figSI_age_sensitivity")
    plt.close(fig)


def run(cfg):
    T = fig_ign(cfg)
    d = load_plots(cfg)
    met = None
    if d is not None:
        met = plot_metrics(d)
        met.round(2).to_csv(product_dir(cfg, compare.settings(cfg)["out_dir"]) / "age_maps_vs_nfi_plots_metrics.csv")
        print(met.round(2).to_string())
        fig_nfi(cfg, d)
        fig_nfi_all(cfg, d)
    fig_sensitivity(cfg, T, met)
