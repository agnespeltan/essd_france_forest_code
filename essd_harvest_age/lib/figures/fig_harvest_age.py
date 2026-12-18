"""Mean-harvest-age figures (step 04): Fig. 6, SI12, SI13, in the essd_disturbances style.

Aggregates are forest-area weighted over TFV×SER cells. Their SE assumes cells of the same
TFV share their error (they often share a donor) and different TFVs are independent:
SE = √(Σ_TFV (Σ_cells a·se)²) / Σ a, with se the cell's total SE (sampling + gap fill).
"""

from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from lib.config import output_path  # noqa: E402
from lib.constants import (  # noqa: E402
    DICT_GROUP_EN,
    DICT_GROUP_TFVS,
    FIGURE_NAMES,
    TFV_GROUP_COLORS,
    TFV_GROUP_ORDER,
)
from lib.strata import normalize_agent, ser_code_to_num  # noqa: E402

AGE = "mean_harvest_age"
SE = "mean_harvest_age_err_total"
Z95 = 1.96

_TICK_SIZE = 14
_SI_HEIGHT = 9.0
_SI_WIDTH = 5.1
_SI_YTICK_SIZE = 9
_SI_TICK_SIZE = 11


# ---------------------------------------------------------------- statistics

def weighted_stats(df: pd.DataFrame) -> tuple[float, float]:
    """Forest-area-weighted mean harvest age and its SE (see module docstring)."""
    d = df.loc[np.isfinite(df[AGE]) & (df[AGE] > 0) & (df["total_area"] > 0)]
    if d.empty:
        return np.nan, np.nan
    mean = float(np.average(d[AGE], weights=d["total_area"]))
    d = d.loc[np.isfinite(d[SE])]
    per_tfv = (d["total_area"] * d[SE]).groupby(d["TFV"]).sum()
    return mean, float(np.sqrt(np.sum(per_tfv**2)) / d["total_area"].sum())


def _fmt_ci95(mean: float, se: float) -> str:
    if not np.isfinite(mean):
        return "n/a"
    half = Z95 * (se if np.isfinite(se) else 0.0)
    return f"{mean:.0f} [{mean - half:.0f}, {mean + half:.0f}]"


def _load_trends(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    tfv = pd.to_numeric(df["TFV"], errors="coerce")
    df = df.loc[tfv.notna() & (tfv > 0) & (tfv < 500) & (tfv != 400)].copy()
    df["TFV"] = df["TFV"].astype(float).astype(int)
    df["ser"] = pd.to_numeric(df["ser"], errors="coerce").astype(int)
    df["total_area"] = pd.to_numeric(df["total_area"], errors="coerce").fillna(0.0)
    df[AGE] = pd.to_numeric(df[AGE], errors="coerce")
    df[SE] = pd.to_numeric(df[SE], errors="coerce")
    df["TFV_group"] = df["TFV"].map(DICT_GROUP_TFVS)
    df["agent"] = normalize_agent(df["agent"])
    return df


def _ser_table(harvest: pd.DataFrame) -> pd.DataFrame:
    rows = [(ser, *weighted_stats(g)) for ser, g in harvest.groupby("ser")]
    out = pd.DataFrame(rows, columns=["ser", AGE, SE])
    out["rel_unc"] = 100.0 * out[SE] / out[AGE]
    return out


def manuscript_values(harvest: pd.DataFrame, ser_names: pd.DataFrame) -> pd.DataFrame:
    """Values quoted in the paper: national, regions, TFV groups, species (mean, SE, 95 % CI)."""
    h = harvest.merge(ser_names, on="ser", how="left")
    name = h["NomSER"].astype(str)
    subsets = [
        ("national", h),
        ("Corsica", h.loc[name.str.contains("Corse", case=False)]),
        ("southern Alps", h.loc[name.str.contains(
            "Alpes internes du Sud|Alpes externes du Sud|Alpes intermédiaires du Sud", case=False)]),
        ("Les Landes", h.loc[name.str.contains("Landes de Gascogne", case=False)]),
        *[(g, h.loc[h["TFV_group"] == g]) for g in TFV_GROUP_ORDER],
        *[(lab, h.loc[h["TFV"] == t]) for t, lab in
          ((19, "poplar"), (51, "maritime pine"), (63, "larch"), (9, "beech"))],
    ]
    rows = []
    for label, d in subsets:
        m, s = weighted_stats(d)
        rows.append({"subset": label, "mean_harvest_age": m, "se": s, "ci95": _fmt_ci95(m, s)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- drawing helpers

def _panel_label(ax, label: str, style: str) -> None:
    x, y, ha, va = {"map": (0.02, 0.97, "left", "top"), "si": (0.0, 1.02, "left", "bottom"),
                    "axes": (-0.02, 1.06, "right", "bottom")}[style]
    ax.text(x, y, label, transform=ax.transAxes, fontsize=14, fontweight="bold",
            ha=ha, va=va, clip_on=False, zorder=20)


def _map(ax, gdf: gpd.GeoDataFrame, column: str, *, cmap: str, fmt, vmin=None, vmax=None,
         outline: gpd.GeoDataFrame | None = None) -> dict | None:
    """SER choropleth; returns the colour-bar spec (attached after layout)."""
    valid = gdf[column].dropna()
    ax.set_axis_off()
    if valid.empty:
        return None
    vmin = float(valid.min()) if vmin is None else float(vmin)
    vmax = float(valid.max()) if vmax is None else float(vmax)
    if vmax <= vmin:
        vmax = vmin + 1.0
    gdf.plot(column=column, ax=ax, cmap=cmap, norm=Normalize(vmin, vmax), edgecolor="none",
             missing_kwds={"color": "lightgray"})
    if outline is not None and not outline.empty:
        outline.plot(ax=ax, facecolor="none", edgecolor="black", linewidth=0.5, zorder=11)
    _panel_label(ax, "a", "map")
    return {"mappable": ax.collections[0], "ticks": [vmin, vmax], "labels": [fmt(vmin), fmt(vmax)]}


def _colorbar_and_title(fig, ax, spec: dict | None, title: str) -> None:
    pos = ax.get_position()
    if spec is not None:
        cax = fig.add_axes([pos.x0 + 0.9 * pos.width, pos.y0 + 0.3 * pos.height,
                            0.03 * pos.width, 0.4 * pos.height])
        cbar = plt.colorbar(spec["mappable"], cax=cax)
        cbar.set_ticks(spec["ticks"])
        cbar.set_ticklabels(spec["labels"], fontsize=_TICK_SIZE)
    fig.text(0.5 * (pos.x0 + pos.x1), pos.y1 + 0.012, title, fontsize=16, ha="center", va="bottom")


def _value_lim(means: list[float], ses: list[float], pad_frac: float) -> tuple[float, float]:
    pairs = [(m, s if np.isfinite(s) else 0.0) for m, s in zip(means, ses) if np.isfinite(m)]
    lo, hi = min(m - s for m, s in pairs), max(m + s for m, s in pairs)
    pad = pad_frac * (hi - lo) if hi > lo else max(abs(hi), 1.0) * pad_frac
    return lo - pad, hi + pad


def _group_dots(ax, harvest: pd.DataFrame, groups: list[str]) -> None:
    stats = [weighted_stats(harvest.loc[harvest["TFV_group"] == g]) for g in groups]
    for x, (g, (m, s)) in enumerate(zip(groups, stats)):
        c = TFV_GROUP_COLORS.get(g, "gray")
        ax.errorbar(x, m, yerr=s, fmt="o", color=c, ecolor=c, markersize=11, capsize=3.5,
                    elinewidth=1.2, zorder=4)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g.replace(" ", "\n") for g in groups], fontsize=_TICK_SIZE)
    ax.tick_params(axis="both", labelsize=_TICK_SIZE)
    ax.tick_params(axis="x", pad=6)
    ax.set_ylabel("Mean harvest age (years)", fontsize=16)
    ax.set_ylim(*_value_lim([m for m, _ in stats], [s for _, s in stats], 0.12))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    _panel_label(ax, "b", "axes")


def _tfv_order(trends: pd.DataFrame) -> list[int]:
    """SI13 order: increasing TFV forest area (each TFV×SER cell once), labelled TFVs only."""
    area = trends.drop_duplicates(["TFV", "ser"]).groupby("TFV")["total_area"].sum().sort_values()
    return [int(t) for t in area.index if float(t) in DICT_GROUP_EN]


def _tfv_dots(ax, harvest: pd.DataFrame, order: list[int]) -> None:
    stats = [weighted_stats(harvest.loc[harvest["TFV"] == t]) for t in order]
    for y, (t, (m, s)) in enumerate(zip(order, stats)):
        if np.isfinite(m):
            c = TFV_GROUP_COLORS.get(DICT_GROUP_TFVS.get(float(t), "Other"), "gray")
            ax.errorbar(m, y, xerr=s, fmt="o", color=c, ecolor=c, markeredgewidth=0.6,
                        markersize=5, capsize=0, elinewidth=0.9, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([DICT_GROUP_EN[float(t)] for t in order], fontsize=_SI_YTICK_SIZE)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Mean harvest age (years)", fontsize=11)
    ax.tick_params(axis="x", labelsize=_SI_TICK_SIZE)
    ax.tick_params(axis="y", labelsize=_SI_YTICK_SIZE, length=3)
    ax.set_xlim(*_value_lim([m for m, _ in stats], [s for _, s in stats], 0.10))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
    _panel_label(ax, "a", "si")


# ---------------------------------------------------------------- entry point

def run_figures(trends_path: str | Path, figure_dir: str | Path, *, ser_shapefile: str | Path,
                france_outline: str | Path | None = None) -> pd.DataFrame:
    """Write Fig. 6, SI12, SI13; return the manuscript values."""
    fig_dir = Path(figure_dir).expanduser()
    fig_dir.mkdir(parents=True, exist_ok=True)
    trends = _load_trends(Path(trends_path))
    harvest = trends.loc[trends["agent"].eq("harvest")]
    if harvest[AGE].notna().sum() == 0:
        raise ValueError(f"No harvest cell with {AGE} in {trends_path}; run 01 first.")

    ser = gpd.read_file(ser_shapefile)
    if "ser_num" not in ser.columns:
        ser["ser_num"] = ser["codeser"].map(ser_code_to_num)
    outline = None
    if france_outline and Path(france_outline).expanduser().is_file():
        outline = gpd.read_file(Path(france_outline).expanduser())
        if ser.crs is not None and outline.crs != ser.crs:
            outline = outline.to_crs(ser.crs)
    gdf = ser.merge(_ser_table(harvest), left_on="ser_num", right_on="ser", how="left")
    paths = {k: fig_dir / v for k, v in FIGURE_NAMES.items()}

    # Fig. 6: SER map + TFV-group means
    fig, (ax_map, ax_gap, ax_dots) = plt.subplots(
        1, 3, figsize=(12.5, 5.0), gridspec_kw={"width_ratios": [1.0, 0.42, 1.35], "wspace": 0.12})
    ax_gap.set_axis_off()
    spec = _map(ax_map, gdf, AGE, cmap="viridis", fmt=lambda v: f"{v:.0f} yr", outline=outline)
    present = set(harvest.loc[harvest[AGE] > 0, "TFV_group"].dropna())
    _group_dots(ax_dots, harvest, [g for g in TFV_GROUP_ORDER if g in present])
    fig.canvas.draw()
    _colorbar_and_title(fig, ax_map, spec, "Mean harvest age")
    fig.savefig(paths["fig6"], dpi=300, bbox_inches="tight", pad_inches=0.30)
    plt.close(fig)

    # SI12: relative uncertainty (total SE / mean) per SER
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    vmax = float(gdf["rel_unc"].max()) if gdf["rel_unc"].notna().any() else 3.0
    spec = _map(ax, gdf, "rel_unc", cmap="hot_r", fmt=lambda v: f"{v:.0f}%", vmin=0.0, vmax=vmax,
                outline=outline)
    fig.canvas.draw()
    plt.tight_layout(pad=0.4)
    _colorbar_and_title(fig, ax, spec, "Mean harvest age")
    fig.savefig(paths["si12"], dpi=300, bbox_inches="tight", pad_inches=0.30)
    plt.close(fig)

    # SI13: per TFV, ordered by forest area
    fig, ax = plt.subplots(figsize=(_SI_WIDTH, _SI_HEIGHT))
    _tfv_dots(ax, harvest, _tfv_order(trends))
    fig.subplots_adjust(top=0.94, bottom=0.08, left=0.28, right=0.98)
    fig.savefig(paths["si13"], dpi=300, bbox_inches="tight", pad_inches=0.20)
    plt.close(fig)

    names = ser[["ser_num", "NomSER"]].drop_duplicates("ser_num").rename(columns={"ser_num": "ser"})
    values = manuscript_values(harvest, names)
    print("  manuscript values (95 % CI = 1.96 × SE):")
    for r in values.itertuples():
        print(f"    {r.subset}: {r.ci95}")
    for p in paths.values():
        print(f"  {p.name}")
    return values


def make_figures(cfg: dict, figure_dir: Path | None = None) -> None:
    """Step 04: figures from the trends + harvest age, manuscript values to CSV."""
    values = run_figures(
        output_path(cfg, "trends_with_harvest_age"),
        figure_dir or Path(cfg["figure_dir"]).expanduser(),
        ser_shapefile=cfg["ser_shapefile"],
        france_outline=cfg.get("france_outline_shapefile"),
    )
    values.to_csv(output_path(cfg, "manuscript_values"), index=False)
