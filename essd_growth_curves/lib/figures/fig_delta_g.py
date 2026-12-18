"""Δ_G figure: GAMI age shift per forest type.

One row per TFV, grouped broadleaf / conifer:
  dots      Δ_G of each GRECO stratum (filled: reliable, hollow grey: not reliable)
  diamond   TFV value (black: median of its reliable strata; white: group value used) with IQR bar
  dashed    broadleaf / conifer group value
Inputs: the per-TFV shift table and its ``_strata.csv`` diagnostics (03_delta_g.py).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lib.figures.constants import DICT_GROUP_EN, FS_O, TFV_GROUP_COLORS

# Same colours as the composition groups of the paper figures.
GROUP_COLORS = {"broadleaf": TFV_GROUP_COLORS["Pure deciduous"], "conifer": TFV_GROUP_COLORS["Pure conifers"]}
INK = "black"
MUTE = "#9c9c9c"
GRID = "#eeeeee"


def _rows(table: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, float], dict[str, float]]:
    """Sort TFVs (broadleaf first, Δ_G descending) and give each a y position under its group header."""
    t = table.copy()
    t["name"] = [DICT_GROUP_EN.get(float(x), str(x)) for x in t["TFV"]]
    t = t.sort_values(["group", "delta_G"], ascending=[True, False]).reset_index(drop=True)
    ypos: dict[int, float] = {}
    header: dict[str, float] = {}
    y = float(len(t) + 2)
    for g in ("broadleaf", "conifer"):
        header[g] = y
        y -= 1
        for i in t.index[t["group"] == g]:
            ypos[i] = y
            y -= 1
        y -= 0.4
    return t, ypos, header


def plot_delta_g(table: pd.DataFrame, strata: pd.DataFrame, out_path: Path,
                 search_range: tuple[float, float] = (-40.0, 25.0), seed: int = 1) -> Path:
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    t, ypos, header = _rows(table)
    lo_r, hi_r = search_range
    xlim = (lo_r - 5, hi_r + 5)
    group_val = t[t["delta_G_source"].str.startswith("group")].groupby("group")["delta_G"].first()
    if group_val.empty or len(group_val) < 2:  # group value of the reliable strata even if no TFV uses it
        rel = strata[strata["reliable"]]
        for g, v in rel.groupby("group")["delta_G_stratum"].median().items():
            group_val.loc[g] = group_val.get(g, v)

    fig, ax = plt.subplots(figsize=(9.0, 11.0))
    ax.axvspan(xlim[0], lo_r, color=GRID, lw=0)
    ax.axvspan(hi_r, xlim[1], color=GRID, lw=0)
    ax.axvline(0, color=MUTE, lw=1)
    rng = np.random.default_rng(seed)
    for i, r in t.iterrows():
        y = ypos[i]
        st = strata[strata["TFV"] == r["TFV"]]
        jit = rng.uniform(-0.18, 0.18, len(st))
        rel = st["reliable"].to_numpy(bool)
        x = st["delta_G_stratum"].to_numpy(float)
        ax.scatter(x[~rel], y + jit[~rel], s=26, facecolors="none", edgecolors=MUTE, lw=1, zorder=2)
        ax.scatter(x[rel], y + jit[rel], s=26, color=GROUP_COLORS[r["group"]], alpha=0.55, lw=0, zorder=3)
        ax.plot([r["delta_G_q25"], r["delta_G_q75"]], [y, y], color=INK, lw=2.5, solid_capstyle="butt", zorder=4)
        own = r["delta_G_source"] == "species"
        ax.scatter([r["delta_G"]], [y], marker="D", s=60, zorder=5,
                   facecolor=INK if own else "white", edgecolor=INK, lw=1.5)
    for g, v in group_val.items():
        rows = [ypos[i] for i in t.index[t["group"] == g]]
        if not rows:
            continue
        ax.plot([v, v], [min(rows) - 0.5, header[g] + 0.2], color=GROUP_COLORS[g], lw=1.2, ls=(0, (4, 3)), zorder=1)
        ax.text(xlim[0] + 0.7, header[g], f"{'Deciduous' if g == 'broadleaf' else 'Conifers'} (group value {v:+.0f} yr)",
                fontsize=FS_O, color=GROUP_COLORS[g], va="center")
    ax.set_yticks([ypos[i] for i in t.index])
    ax.set_yticklabels(t["name"], fontsize=FS_O, color=INK)
    ax.set_xlim(*xlim)
    ax.set_ylim(min(ypos.values()) - 0.8, header["broadleaf"] + 0.8)
    ax.set_xlabel(r"$\Delta_G$ (years), added to GAMI ages", fontsize=FS_O, color=INK)
    ax.tick_params(axis="both", labelsize=FS_O)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    handles = [
        Line2D([], [], marker="o", ls="", color=GROUP_COLORS["broadleaf"], alpha=0.55, label="GRECO stratum, deciduous"),
        Line2D([], [], marker="o", ls="", color=GROUP_COLORS["conifer"], alpha=0.55, label="GRECO stratum, conifers"),
        Line2D([], [], marker="o", ls="", markerfacecolor="none", markeredgecolor=MUTE,
               label="GRECO stratum, not reliable"),
        Line2D([], [], marker="D", ls="-", color=INK, lw=2, label="forest-type value (median, 25–75 %)"),
        Line2D([], [], marker="D", ls="-", color=INK, markerfacecolor="white", lw=2,
               label="group value used (median, 25–75 %)"),
        Line2D([], [], color="#dddddd", lw=8, label=f"outside the search range ({lo_r:+.0f} to {hi_r:+.0f} yr)"),
    ]
    fig.legend(handles=handles, fontsize=FS_O - 1, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def run_delta_g_figure(cfg: dict[str, Any], figure_dir: Path) -> Path:
    """Read the Δ_G tables and write ``Figure_SI_delta_G.png`` to ``figure_dir``."""
    from lib.fit.age_shifts import simple_shift_settings
    from lib.fit.pipeline import age_shifts_path

    path = age_shifts_path(cfg)
    strata_path = path.with_name(path.stem + "_strata.csv")
    table = pd.read_csv(path, dtype={"TFV": str})
    strata = pd.read_csv(strata_path, dtype={"TFV": str})
    rng = simple_shift_settings(cfg)["delta_g_range"]
    return plot_delta_g(table, strata, Path(figure_dir) / "Figure_SI_delta_G.png",
                        search_range=(float(rng[0]), float(rng[1])))
