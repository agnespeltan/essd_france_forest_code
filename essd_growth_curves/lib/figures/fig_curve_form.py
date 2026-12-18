"""SI figure: CR vs CR + linear (``Figure_SI_curve_form.png``; same style as the paper figures).

a   per TFV × GRECO, the AIC gain of the linear term per data point,
    [AIC(CR + linear) − AIC(CR)] / n with n ≈ 3 × age points (central fits store both AICs);
    open circle: CR kept by the ``best`` rule (gain not larger than ``best_daic``).
b–e per stratum, R30, AGB80, t75 and the fit R² of the CR-only fit (x) against the CR + linear-only fit (y)
    (sensitivity runs ``curve_form_cr`` / ``curve_form_cr_linear`` of 05_sensitivity.py), 1:1 line.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.constants import TFV_GROUP
from lib.figures.constants import (
    BUBBLE_ALPHA,
    DICT_GROUP_EN,
    FS_O,
    RS_CARBON,
    TFV_GROUP_COLORS,
    TFV_GROUP_ORDER,
)

KEY = ["TFV", "greco"]
METRICS = [
    ("R30", r"R$_{30}$ (MgC ha$^{-1}$ yr$^{-1}$)", RS_CARBON),
    ("AGB80", r"AGB$_{80}$ (MgC ha$^{-1}$)", RS_CARBON),
    ("t75", r"t$_{75}$ (years)", 1.0),
    ("R2", r"fit R$^2$", 1.0),
]


def _fitted(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, dtype={"TFV": str, "greco": str})
    return d.loc[d["gap_filled"] == 0].copy()


def plot_curve_form(central: pd.DataFrame, cr: pd.DataFrame, crl: pd.DataFrame, out: Path,
                    best_daic: float = 2.0) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D

    c = central.copy()
    c["group"] = c["TFV"].map(lambda t: TFV_GROUP.get(float(t), "Other"))
    c["daic"] = c["aic_crl"] - c["aic_cr"]
    c["daic_pp"] = c["daic"] / (3.0 * c["total_age_points"])
    c["cr_kept"] = c["curve_form"] == "cr"
    order = (c.groupby(["group", "TFV"])["daic_pp"].median().reset_index()
             .assign(g=lambda x: x["group"].map({g: i for i, g in enumerate(TFV_GROUP_ORDER)}).fillna(9))
             .sort_values(["g", "daic_pp"]))
    tfvs, grecos = order["TFV"].tolist(), sorted(c["greco"].unique())
    Z = c.pivot(index="TFV", columns="greco", values="daic_pp").reindex(index=tfvs, columns=grecos)
    kept = c.pivot(index="TFV", columns="greco", values="cr_kept").reindex(index=tfvs, columns=grecos)

    fig = plt.figure(figsize=(12.5, 11.5))
    gs = fig.add_gridspec(len(METRICS), 2, width_ratios=[1.6, 1], wspace=0.32, hspace=0.45)
    a = fig.add_subplot(gs[:, 0])
    # Sequential: the linear term never makes the fit worse by more than its AIC penalty (≈ 0).
    cmap = LinearSegmentedColormap.from_list("gain", ["#0b3d91", "#4f8fdc", "#b9d6f5", "#f4f4f4"])
    norm = Normalize(vmin=-2.0, vmax=0.0)
    im = a.imshow(Z.clip(-2.0, 0.0).to_numpy(float), cmap=cmap, norm=norm, aspect="auto")
    for i in range(len(tfvs)):
        for j in range(len(grecos)):
            if kept.iat[i, j] is True:
                a.plot(j, i, marker="o", ms=7, mfc="white", mec="black", mew=1.2)
    a.set_xticks(range(len(grecos)))
    a.set_xticklabels(grecos, fontsize=FS_O)
    a.set_yticks(range(len(tfvs)))
    a.set_yticklabels([DICT_GROUP_EN.get(float(t), t) for t in tfvs], fontsize=FS_O - 1)
    for lab, t in zip(a.get_yticklabels(), tfvs):
        lab.set_color(TFV_GROUP_COLORS.get(TFV_GROUP.get(float(t)), "black"))
    a.set_xticks(np.arange(-0.5, len(grecos)), minor=True)
    a.set_yticks(np.arange(-0.5, len(tfvs)), minor=True)
    a.grid(which="minor", color="white", lw=1.5)
    a.tick_params(which="minor", length=0)
    a.set_xlabel("Large ecological region (GRECO)", fontsize=FS_O)
    cb = fig.colorbar(im, ax=a, orientation="horizontal", fraction=0.035, pad=0.07, extend="min")
    cb.set_label("[AIC(CR + linear) − AIC(CR)] per data point\n(darker: linear term helps more; empty: no fit)", fontsize=FS_O)
    cb.ax.tick_params(labelsize=FS_O)
    a.text(-0.42, 1.01, "a", transform=a.transAxes, fontsize=14, fontweight="bold", va="bottom")

    m = cr.merge(crl, on=KEY, suffixes=("_cr", "_crl"))
    m["group"] = m["TFV"].map(lambda t: TFV_GROUP.get(float(t), "Other"))
    colors = m["group"].map(TFV_GROUP_COLORS).fillna("0.5")
    for k, (metric, label, scale) in enumerate(METRICS):
        ax = fig.add_subplot(gs[k, 1])
        x, y = m[f"{metric}_50_cr"] * scale, m[f"{metric}_50_crl"] * scale
        ok = np.isfinite(x) & np.isfinite(y)
        lo, hi = float(min(x[ok].min(), y[ok].min())), float(max(x[ok].max(), y[ok].max()))
        pad = 0.05 * (hi - lo)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], color="black", lw=1, ls="--", zorder=1)
        ax.scatter(x[ok], y[ok], s=14, c=colors[ok], alpha=BUBBLE_ALPHA, edgecolors="none", zorder=2)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        ax.set_xlabel(f"CR only: {label}", fontsize=FS_O - 1)
        ax.set_ylabel("CR + linear only", fontsize=FS_O - 1)
        ax.tick_params(labelsize=FS_O - 1)
        if metric == "R2":  # absolute difference: R² is already a fraction
            med = float(np.nanmedian(y[ok] - x[ok]))
            note = f"median {med:+.2f}"
        else:
            med = float(np.nanmedian(100.0 * (y[ok] - x[ok]) / x[ok]))
            note = f"median {med:+.0f} %"
        ax.text(0.96, 0.06, note, transform=ax.transAxes, fontsize=FS_O - 1, ha="right")
        ax.text(-0.34, 1.0, "bcde"[k], transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom")

    handles = [Line2D([], [], marker="o", ls="", color=col, alpha=BUBBLE_ALPHA, markersize=6,
                      markeredgecolor="none", label=g) for g, col in TFV_GROUP_COLORS.items()]
    handles += [Line2D([], [], marker="o", ls="", mfc="white", mec="black", mew=1.2, markersize=8,
                       label=f"CR kept (gain ≤ {best_daic:g} AIC units)"),
                Line2D([], [], color="black", lw=1, ls="--", label="1:1")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=FS_O, frameon=False, bbox_to_anchor=(0.5, -0.07))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def run_curve_form_figure(cfg: dict[str, Any], figure_dir: Path) -> Path | None:
    from lib.paths import curves_path
    from lib.sensitivity import sensitivity_dir

    runs = sensitivity_dir(cfg) / "curve_form"
    paths = [runs / f"net_accumulation_curves_agb_curve_form_{f}.csv" for f in ("cr", "cr_linear")]
    if not all(p.is_file() for p in paths):
        print(f"no forced-form runs in {runs}: run 05_sensitivity.py (sweep curve_form) first")
        return None
    best_daic = float((cfg.get("simple") or {}).get("best_daic", 2.0))
    return plot_curve_form(_fitted(curves_path(cfg, "agb")), _fitted(paths[0]), _fitted(paths[1]),
                           Path(figure_dir) / "Figure_SI_curve_form.png", best_daic)
