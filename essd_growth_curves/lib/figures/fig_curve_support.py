"""SI figure: what supports each net accumulation curve (``Figure_SI_curve_support.png``).

One cell per TFV × GRECO (rows: forest types by group, as in Figure_SI_curve_form; columns: GRECO):

a   ``curve_form``: CR or CR + linear (``best`` rule);
b   ``shape_source``: (b, c) fitted on the stratum, or taken from the TFV fitted on all its strata
    (b on a bound);
c   ``age_max_supported``: oldest age (yr, after the Δ_G shift) with data behind the fit; the curve is
    not supported beyond it and must not be extrapolated.

Hatched cells are gap-filled (no fit of their own: the donor's curve and support); blank cells have no curve.
Legend shares are of forest area (TFV × GRECO pixel counts, ``figures.area_parquet``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.constants import TFV_GROUP
from lib.figures.constants import DICT_GROUP_EN, FS_O, TFV_GROUP_COLORS, TFV_GROUP_ORDER

# Reference categorical palette, slots 1–4 in fixed order (panel a: 1–2, panel b: 3–4).
FORM_COLORS = {"cr": "#257de0", "cr_linear": "#f47230"}
FORM_LABELS = {"cr": "CR", "cr_linear": "CR + linear"}
SHAPE_COLORS = {"stratum": "#00b894", "species": "#f2a600"}
SHAPE_LABELS = {"stratum": "stratum (b, c)", "species": "forest-type (b, c), b on a bound"}
# Sequential blue, steps 250 → 700 (light surface: no step lighter than 250).
SEQ = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96", "#0e3d7e"]
INK, INK2, GAP_EDGE = "#191919", "#666666", "#666666"


def _area(cfg: dict[str, Any]) -> pd.DataFrame | None:
    p = (cfg.get("figures") or {}).get("area_parquet")
    if not p or not Path(p).expanduser().is_file():
        return None
    a = pd.read_parquet(Path(p).expanduser()).rename(columns={"grid": "greco"})
    a = a[pd.to_numeric(a["TFV"], errors="coerce").notna()].copy()
    a["TFV"] = a["TFV"].astype(float).astype(int).astype(str)
    a["greco"] = a["greco"].astype(str)
    return a.groupby(["TFV", "greco"], as_index=False)["valid_pixel_count"].sum()


def plot_curve_support(curves: pd.DataFrame, area: pd.DataFrame | None, out: Path) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.patches import Patch, Rectangle

    c = curves.copy()
    c["TFV"] = c["TFV"].astype(str)
    c["greco"] = c["greco"].astype(str)
    c = c[c["TFV"] != "forest"]
    c["A"] = 1.0
    if area is not None:
        c = c.merge(area, on=["TFV", "greco"], how="left")
        c["A"] = c["valid_pixel_count"].fillna(0.0)
    c["group"] = c["TFV"].map(lambda t: TFV_GROUP.get(float(t), "Other"))
    gi = {g: i for i, g in enumerate(TFV_GROUP_ORDER)}
    tfvs = (c.drop_duplicates("TFV").assign(g=lambda x: x["group"].map(gi).fillna(9), t=lambda x: x["TFV"].astype(float))
            .sort_values(["g", "t"])["TFV"].tolist())
    grecos = sorted(c["greco"].unique())

    def grid(col):
        return c.pivot(index="TFV", columns="greco", values=col).reindex(index=tfvs, columns=grecos)

    def share(mask):
        return 100.0 * c.loc[mask, "A"].sum() / c["A"].sum()

    gap = grid("gap_filled").fillna(0).astype(bool).to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 10.5), sharey=True, gridspec_kw={"wspace": 0.08})

    def frame(ax, letter, title):
        ax.set_xticks(range(len(grecos)))
        ax.set_xticklabels(grecos, fontsize=FS_O, color=INK2)
        ax.set_xticks(np.arange(-0.5, len(grecos)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(tfvs)), minor=True)
        ax.grid(which="minor", color="white", lw=2)  # 2 px surface gap between cells
        ax.tick_params(which="both", length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xlabel("Large ecological region (GRECO)", fontsize=FS_O, color=INK2)
        ax.set_title(title, fontsize=FS_O + 1, color=INK, loc="left", pad=8)
        ax.text(-0.02, 1.01, letter, transform=ax.transAxes, fontsize=14, fontweight="bold", va="bottom", ha="right")
        for i, j in zip(*np.nonzero(gap)):
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, hatch="////", edgecolor=GAP_EDGE, lw=0))

    def categorical(ax, col, colors):
        keys = list(colors)
        Z = grid(col).apply(lambda s: s.map({k: i for i, k in enumerate(keys)})).to_numpy(float)
        ax.imshow(np.ma.masked_invalid(Z), cmap=ListedColormap([colors[k] for k in keys]),
                  norm=BoundaryNorm(np.arange(-0.5, len(keys)), len(keys)), aspect="auto", interpolation="nearest")

    categorical(axes[0], "curve_form", FORM_COLORS)
    frame(axes[0], "a", "Curve form")
    categorical(axes[1], "shape_source", SHAPE_COLORS)
    frame(axes[1], "b", "Shape (b, c) source")

    xs = grid("age_max_supported").to_numpy(float)
    bounds = [40, 60, 70, 80, 90, 100, 150]
    im = axes[2].imshow(np.ma.masked_invalid(xs), cmap=ListedColormap(SEQ), norm=BoundaryNorm(bounds, len(SEQ)),
                        aspect="auto", interpolation="nearest")
    frame(axes[2], "c", "Oldest supported age (yr)")
    cax = axes[2].inset_axes([0.0, -0.115, 1.0, 0.022])  # under the panel: a, b, c keep the same height
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=bounds)
    cb.set_label("age_max_supported (yr, Δ_G-shifted)\ncurves must not be extrapolated beyond it",
                 fontsize=FS_O - 1, color=INK2)
    cb.ax.tick_params(labelsize=FS_O - 1, colors=INK2, length=0)
    cb.outline.set_visible(False)

    axes[0].set_yticks(range(len(tfvs)))
    axes[0].set_yticklabels([DICT_GROUP_EN.get(float(t), t) for t in tfvs], fontsize=FS_O - 1)
    for lab, t in zip(axes[0].get_yticklabels(), tfvs):
        lab.set_color(TFV_GROUP_COLORS.get(TFV_GROUP.get(float(t)), INK))

    fitted = ~c["gap_filled"].astype(bool)
    h_form = [Patch(facecolor=FORM_COLORS[k], label=f"{FORM_LABELS[k]}  ({share(c.curve_form == k):.0f} % of forest)")
              for k in FORM_COLORS]
    h_shape = [Patch(facecolor=SHAPE_COLORS[k],
                     label=f"{SHAPE_LABELS[k]}  ({share(fitted & (c.shape_source == k)):.0f} %)") for k in SHAPE_COLORS]
    h_gap = [Patch(facecolor="white", edgecolor=GAP_EDGE, hatch="////", label=f"gap-filled  ({share(~fitted):.0f} %)")]
    axes[0].legend(handles=h_form + h_gap, loc="upper left", bbox_to_anchor=(0, -0.07), fontsize=FS_O - 1, frameon=False)
    axes[1].legend(handles=h_shape + h_gap, loc="upper left", bbox_to_anchor=(0, -0.07), fontsize=FS_O - 1,
                   frameon=False)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def run_curve_support_figure(cfg: dict[str, Any], figure_dir: Path) -> Path:
    from lib.paths import curves_path

    curves = pd.read_csv(curves_path(cfg, "agb"), dtype={"TFV": str, "greco": str})
    return plot_curve_support(curves, _area(cfg), Path(figure_dir) / "Figure_SI_curve_support.png")
