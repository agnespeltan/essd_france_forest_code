"""Raw annual series beside the fitted values for example strata (SI figure).

For a few SER × TFV × agent strata fitted at SER level, the annual disturbance rate and
mean fragment size are rebuilt with the same aggregation as 02 (``_aggregate_annual``,
quiet years as rate 0), and drawn with what the trends table reports for that stratum:
the Sen line over the fit window, the period level (mean rate / median fragment size)
and the published 2020 level with its 1σ error. The series are also written to CSV.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files only, never open windows
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from lib.config import excluded_tfv_set
from lib.figures.common import dict_group_en
from lib.levels import LEVEL_METRICS, YEAR_REF
from lib.trends.pipeline import _aggregate_annual, prepare_patches

SER_COLS = ["TFV", "FT", "ser", "GRECO", "BG"]

# (agent, TFV, SER, what the series shows). Large SER-fitted strata: harvest with and
# without a significant rate trend, natural with a sustained high rate and with a single peak.
EXAMPLE_STRATA = (
    ("harvest", "1", 640, "significant rate increase"),
    ("harvest", "100", 320, "no rate trend"),
    ("natural", "51", 621, "no rate trend, high rate, peak 2010–2011"),
    ("natural", "61", 411, "no rate trend, single peak in 2000"),
)

# metric → (series column, y label, scale to plotted unit)
_PANELS = {
    "disturbance_rate": ("disturbance_rate", "Disturbance rate (%)", 100.0),
    "mean_patch_size": ("mean_patch_size", "Mean fragment size (ha)", None),
}
_AGENT_COLOR = {"harvest": "#1f77b4", "natural": "#d62728"}
_MODE_LABEL = {"sen_line": "Sen line", "significant_line": "significant line",
               "period_mean": "period level"}


def example_annual_series(cfg: dict, strata=EXAMPLE_STRATA) -> pd.DataFrame:
    """Annual SER-level series (as fitted in 02) for the example strata."""
    ys, ye = int(cfg["year_start"]), int(cfg["year_end"])
    raw = pd.read_parquet(Path(cfg["patches_parquet"]).expanduser())
    df = prepare_patches(raw, excluded_tfv_set(cfg))
    keys = pd.DataFrame([(a, str(t), int(s)) for a, t, s, _ in strata], columns=["agent", "TFV", "ser"])
    df["ser"] = pd.to_numeric(df["ser"], errors="coerce").astype(int)
    df = df.merge(keys, on=["agent", "TFV", "ser"], how="inner")
    df = df.loc[df["year"] >= ys]
    agg = _aggregate_annual(df, SER_COLS, ys, ye)
    return agg[["agent", "TFV", "ser", "GRECO", "year", "disturbed_area", "total_area",
                "patch_count", "disturbance_rate", "mean_patch_size"]]


def _row(trends: pd.DataFrame, agent: str, tfv: str, ser: int) -> pd.Series:
    t = trends.loc[(trends["agent"] == agent) & (trends["TFV"].astype(str) == tfv)
                   & (pd.to_numeric(trends["ser"], errors="coerce") == ser)]
    if len(t) != 1:
        raise ValueError(f"expected one trends row for {agent} TFV {tfv} SER {ser}, got {len(t)}")
    return t.iloc[0]


def _f(row: pd.Series, col: str) -> float:
    v = pd.to_numeric(row.get(col), errors="coerce")
    return float(v) if pd.notna(v) else np.nan


def _draw(ax, years, y, row, metric, year_start, year_end, color):
    col, ylabel, scale = _PANELS[metric]
    unit = LEVEL_METRICS[metric][3]
    to_plot = scale if scale is not None else unit
    ax.bar(years, y * to_plot, color=color, alpha=0.35, width=0.8)
    notes = []

    x = np.array([year_start, year_end], dtype=float)
    a, b = _f(row, f"intercept_{metric}"), _f(row, f"slope_{metric}")
    if np.isfinite(a) and np.isfinite(b):
        sig = row.get(f"trend_{metric}") in ("increasing", "decreasing")
        q = _f(row, f"qvalue_{metric}")
        ax.plot(x, (a + b * (x - year_start)) * to_plot, color="black", lw=1.6,
                ls="-" if sig else "--")
        notes.append(f"Sen line q = {q:.3f}" if np.isfinite(q) else "Sen line")

    period = _f(row, f"{metric}_period")  # already in output unit (ha or fraction)
    period_se = _f(row, f"{metric}_period_error")
    out_scale = 100.0 if metric == "disturbance_rate" else 1.0
    if np.isfinite(period):
        p, s = period * out_scale, (period_se if np.isfinite(period_se) else 0.0) * out_scale
        ax.axhline(p, color="0.35", lw=1.2, ls=":")
        ax.axhspan(p - s, p + s, color="0.6", alpha=0.18, lw=0)

    level, level_se = _f(row, f"{metric}_2020"), _f(row, f"{metric}_2020_error")
    if np.isfinite(level):
        ax.errorbar([YEAR_REF], [level * out_scale],
                    yerr=[[0.0 if not np.isfinite(level_se) else level_se * out_scale]],
                    fmt="D", color=color, mec="black", ms=7, capsize=3, zorder=5)
        mode = _MODE_LABEL.get(str(row.get("level_mode", "")), str(row.get("level_mode", "")))
        notes.append(f"2020 level: {mode}")
    ax.text(0.055, 0.97, "; ".join(notes), transform=ax.transAxes, va="top", fontsize=8.5)
    ax.set_ylabel(ylabel)
    ax.set_xlim(year_start - 1, year_end + 1)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.18)  # headroom for the panel note


def plot_example_series(series: pd.DataFrame, trends: pd.DataFrame, save_path: Path, *,
                        year_start: int, year_end: int, strata=EXAMPLE_STRATA) -> Path:
    """One row per stratum: rate (left) and mean fragment size (right)."""
    n = len(strata)
    fig, axes = plt.subplots(n, 2, figsize=(13, 3.1 * n), sharex=True, squeeze=False)
    letters = iter("abcdefghijklmnopqrstuvwxyz")
    for i, (agent, tfv, ser, why) in enumerate(strata):
        row = _row(trends, agent, tfv, ser)
        s = series.loc[(series["agent"] == agent) & (series["TFV"] == tfv) & (series["ser"] == ser)]
        s = s.sort_values("year")
        name = dict_group_en.get(float(tfv), tfv).replace("\n", " ")
        area_kha = float(row["total_area"]) * 1e3
        for j, metric in enumerate(_PANELS):
            ax = axes[i, j]
            _draw(ax, s["year"].to_numpy(), s[_PANELS[metric][0]].to_numpy(dtype=float), row,
                  metric, year_start, year_end, _AGENT_COLOR[agent])
            ax.text(0.01, 0.97, next(letters), transform=ax.transAxes, va="top", fontweight="bold")
        axes[i, 0].set_title(
            f"{agent.capitalize()} — {name}, SER {ser} (GRECO {row['GRECO']}, "
            f"{area_kha:.0f} kha forest): {why}", loc="left", fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel("Year")
    handles = [
        Patch(color=_AGENT_COLOR["harvest"], alpha=0.35, label="annual value, harvest (raw)"),
        Patch(color=_AGENT_COLOR["natural"], alpha=0.35, label="annual value, natural (raw)"),
        Line2D([], [], color="black", lw=1.6, label="Sen line, significant (FDR q < 0.05)"),
        Line2D([], [], color="black", lw=1.6, ls="--", label="Sen line, not significant"),
        Line2D([], [], color="0.35", ls=":", label="period mean (rate) / median (size) ± 1σ"),
        Line2D([], [], marker="D", color="0.5", mec="black", ls="none",
               label="published 2020 level ± 1σ"),
    ]
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return save_path


def write_example_series(cfg: dict, trends_csv: Path, fig_dir: Path,
                         save_name: str = "Figure_SI14_annual_series_examples.png") -> Path:
    """Write the example series CSV (output_dir) and the SI figure (fig_dir)."""
    ys, ye = int(cfg["year_start"]), int(cfg["year_end"])
    series = example_annual_series(cfg)
    trends = pd.read_csv(trends_csv)
    csv = Path(cfg["output_dir"]).expanduser() / "disturbance_example_annual_series.csv"
    out = series.copy()
    out["mean_patch_size_ha"] = out.pop("mean_patch_size") * LEVEL_METRICS["mean_patch_size"][3]
    out.to_csv(csv, index=False)
    print(f"Example annual series → {csv}")
    return plot_example_series(series, trends, Path(fig_dir) / save_name, year_start=ys, year_end=ye)
