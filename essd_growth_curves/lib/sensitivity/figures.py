"""SI figures of the sensitivity runs (inputs: ``sensitivity_summary.csv`` and
``sensitivity_pairs.csv`` from 05_sensitivity.py). One row per run (grouped by sweep, in the
``sensitivity.order`` order); dot = median, bar = 25–75 % (same dot style as Fig. SI1).

* ``fig_sensitivity``: over the strata fitted in both runs, change of each stratum's median curve
  against the central run in % for R30, AGB80, t75, and the change of its fit R² (q50, absolute).
* ``fig_sensitivity_nfi``: against the NFI age-class means, per unit (species TFV; GRECO), with the
  area-weighted median curve of the unit's fitted strata: RS − NFI in % of NFI for R30, AGB80, t75,
  and the RMSE of AGB over the NFI age classes (MgC ha⁻¹).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# (column prefix in the curves CSV, x label, relative change in %?)
COLUMNS = [
    ("R30", r"R$_{30}$ change vs central (%)", True),
    ("AGB80", r"AGB$_{80}$ change vs central (%)", True),
    ("t75", r"t$_{75}$ change vs central (%)", True),
    ("R2", r"R$^2$ change vs central", False),
]
KEY = ["TFV", "greco"]
from lib.figures.constants import BUBBLE_ALPHA, FS_O  # noqa: E402  (same style as the paper figures)

INK, MUTED, GRID = "black", "#8a8983", "#e6e5e0"
DOT = "0.35"       # one neutral colour: the runs are not composition groups
DOT_SIZE = 130
RUN_LABELS = {"central": "Central", "dGq25": r"$\Delta_G$ 25 % quartile", "dGq75": r"$\Delta_G$ 75 % quartile",
              "dG0": r"$\Delta_G$ = 0", "cr_c3": "CR, c = 3 (Robinson)",
              "c_fixed_1": "c = 1 (no lag)", "c_max_5": "c ≤ 5", "c_max_20": "c ≤ 20", "curve_family_mono": r"$a(1 - c\,e^{-bt})$ [+ d t]",
              "curve_family_logistic": r"logistic $a/(1 + c\,e^{-bt})$ [+ d t]",
              "curve_form_cr": "CR only", "curve_form_cr_linear": "CR + linear only",
              "fallback_b_hi_0": "b = 1 kept (no TFV shape)",
              "efda_min_abs_dnbr_0.1": "dNBR ≥ 0.10", "efda_min_abs_dnbr_0.44": "dNBR ≥ 0.44",
              "efda_prior_events_sr": "young px: no earlier SR event",
              "efda_prior_events_any": "young px: no earlier event"}
NOTE = ("Each run refits all curves and is scored against the NFI age-class means, using the area-weighted "
        "median curve per species and per GRECO (gap-filled strata excluded).")
KEY_LABELS = {"tail_trim_age_": "trim age ", "tail_trim_delta_": r"trim tolerance $\delta$ ",
              "tail_trim_patience_": "trim patience ", "r2_min_": r"R$^2$ min ", "cr_b_min_": "b min ",
              "min_age_gami_": "GAMI min age ", "best_daic_": r"best: $\Delta$AIC "}


def run_label(run: str) -> str:
    if run in RUN_LABELS:
        return RUN_LABELS[run]
    for k, v in KEY_LABELS.items():
        if run.startswith(k):
            return v + run[len(k):].replace("none", "off")
    return run


def stratum_changes(summary: pd.DataFrame) -> pd.DataFrame:
    """Per run and metric: median, 25 % and 75 % of the per-stratum change (%) vs the central run."""
    cols = [f"{m}_50" for m, _, _ in COLUMNS]

    def load(path: str) -> pd.DataFrame:
        d = pd.read_csv(path, dtype={"TFV": str, "greco": str})
        return d.loc[d["gap_filled"] == 0, KEY + cols]

    central = load(summary.loc[summary["sweep"] == "central", "curve_csv"].iloc[0])
    rows = []
    for r in summary.itertuples():
        m = central.merge(load(r.curve_csv), on=KEY, suffixes=("_c", "_r"))
        rec = {"sweep": r.sweep, "run": r.run, "n_common": len(m)}
        for metric, _, rel in COLUMNS:
            c = f"{metric}_50"
            diff = m[c + "_r"] - m[c + "_c"]
            pct = (100.0 * diff / m[c + "_c"] if rel else diff).replace([np.inf, -np.inf], np.nan).dropna()
            q = pct.quantile([0.25, 0.5, 0.75]) if len(pct) else pd.Series([np.nan] * 3, index=[0.25, 0.5, 0.75])
            rec[f"{metric}_q25"], rec[f"{metric}_median"], rec[f"{metric}_q75"] = q[0.25], q[0.5], q[0.75]
        rows.append(rec)
    return pd.DataFrame(rows)


def fig_sensitivity(summary: pd.DataFrame, out: Path) -> Path:
    s = stratum_changes(summary.reset_index(drop=True))
    s.to_csv(out.with_name(out.stem + "_stratum_change.csv"), index=False)
    y = np.arange(len(s))[::-1]
    fig, axes = plt.subplots(1, len(COLUMNS), figsize=(3.6 * len(COLUMNS), 0.36 * len(s) + 1.8), sharey=True)
    for k, (ax, (metric, label, _)) in enumerate(zip(axes, COLUMNS)):
        lo, med, hi = s[f"{metric}_q25"], s[f"{metric}_median"], s[f"{metric}_q75"]
        for yy, a, b in zip(y, lo, hi):  # SI1 style: rounded bar, translucent bubble without edge
            ax.plot([a, b], [yy, yy], color=DOT, linewidth=2.4, solid_capstyle="round", zorder=2)
        ax.scatter(med, y, s=DOT_SIZE, c=DOT, alpha=BUBBLE_ALPHA, edgecolors="none", zorder=3, clip_on=False)
        ax.axvline(0.0, color=MUTED, lw=1, ls=":", zorder=1)
        ax.set_xlabel(label, fontsize=FS_O)
        ax.tick_params(axis="x", labelsize=FS_O)
        if k:
            ax.tick_params(axis="y", length=0)
        ax.margins(x=0.08)
        ax.text(-0.22 if k == 0 else -0.08, 1.04, "abcd"[k], transform=ax.transAxes, fontsize=14,
                fontweight="bold", va="bottom")
    sweeps = s["sweep"].tolist()
    for i in range(1, len(s)):
        if sweeps[i] != sweeps[i - 1]:
            for ax in axes:
                ax.axhline(y[i] + 0.5, color=GRID, lw=0.8)
    labels = [f"{run_label(r)} (n = {n})" for r, n in zip(s["run"], s["n_common"])]
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=FS_O - 1)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=DOT, alpha=BUBBLE_ALPHA, markersize=11, markeredgecolor="none",
                label="median of strata"),
         Line2D([], [], color=DOT, lw=2.4, label="25–75 % of strata")]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=FS_O, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Figure → {out}")
    return out


# ---------------------------------------------------------------------------- vs NFI
NFI_COLUMNS = [
    ("R30", r"R$_{30}$: RS − NFI (% of NFI)"),
    ("AGB80", r"AGB$_{80}$: RS − NFI (% of NFI)"),
    ("t75", r"t$_{75}$: RS − NFI (% of NFI)"),
    ("agb_rmse", "AGB RMSE vs NFI (MgC ha$^{-1}$)"),
]
LEVELS = [("species", "per species (TFV)", "#2f6f8f", 0.17), ("greco", "per GRECO", "#c26a2d", -0.17)]


def nfi_unit_errors(pairs: pd.DataFrame) -> pd.DataFrame:
    """Per run × level × unit: relative error (%) of R30, AGB80, t75 and the AGB RMSE over the NFI classes."""
    p = pairs.loc[np.isfinite(pairs["nfi"]) & np.isfinite(pairs["rs"])].copy()
    key = ["sweep", "run", "level", "unit"]
    head = p.loc[p["metric"].isin(["R30", "AGB80", "t75"])].copy()
    head["err"] = 100.0 * (head["rs"] - head["nfi"]) / head["nfi"]
    wide = head.pivot_table(index=key, columns="metric", values="err").reset_index()
    traj = p.loc[p["metric"].str.startswith("AGB@")].copy()
    traj["se"] = (traj["rs"] - traj["nfi"]) ** 2
    rmse = traj.groupby(key, as_index=False)["se"].mean()
    rmse["agb_rmse"] = np.sqrt(rmse.pop("se"))
    return wide.merge(rmse, on=key, how="outer")


def fig_sensitivity_nfi(summary: pd.DataFrame, pairs: pd.DataFrame, out: Path) -> Path:
    """Each run vs the NFI age-class means: per-unit spread (median, 25–75 %), species and GRECO."""
    from matplotlib.lines import Line2D

    runs = summary[["sweep", "run"]].reset_index(drop=True)
    err = nfi_unit_errors(pairs)
    stats = err.groupby(["run", "level"])[[m for m, _ in NFI_COLUMNS]].quantile([0.25, 0.5, 0.75])
    stats.to_csv(out.with_name(out.stem + "_units.csv"))
    y = np.arange(len(runs))[::-1].astype(float)
    pos = dict(zip(runs["run"], y))
    fig, axes = plt.subplots(1, len(NFI_COLUMNS), figsize=(3.6 * len(NFI_COLUMNS), 0.36 * len(runs) + 2.1),
                             sharey=True)
    for k, (ax, (metric, label)) in enumerate(zip(axes, NFI_COLUMNS)):
        for level, _, colour, dy in LEVELS:
            sub = err.loc[err["level"] == level].groupby("run")[metric]
            q = sub.quantile([0.25, 0.5, 0.75]).unstack()
            q = q.loc[[r for r in runs["run"] if r in q.index]]
            yy = np.array([pos[r] for r in q.index]) + dy
            for yv, a, b in zip(yy, q[0.25], q[0.75]):
                ax.plot([a, b], [yv, yv], color=colour, linewidth=2.0, solid_capstyle="round", zorder=2)
            ax.scatter(q[0.5], yy, s=DOT_SIZE * 0.6, c=colour, alpha=0.85, edgecolors="white", linewidths=0.8,
                       zorder=3, clip_on=False)
            if "central" in q.index:  # central median as a reference line per level
                ax.axvline(q.loc["central", 0.5], color=colour, lw=0.9, ls="--", alpha=0.6, zorder=1)
        if metric != "agb_rmse":
            ax.axvline(0.0, color=MUTED, lw=1, ls=":", zorder=1)
        ax.set_xlabel(label, fontsize=FS_O)
        ax.tick_params(axis="x", labelsize=FS_O)
        if k:
            ax.tick_params(axis="y", length=0)
        ax.margins(x=0.08)
        ax.text(-0.22 if k == 0 else -0.08, 1.04, "abcd"[k], transform=ax.transAxes, fontsize=14,
                fontweight="bold", va="bottom")
    sweeps = runs["sweep"].tolist()
    for i in range(1, len(runs)):
        if sweeps[i] != sweeps[i - 1]:
            for ax in axes:
                ax.axhline(y[i] + 0.5, color=GRID, lw=0.8)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([run_label(r) for r in runs["run"]], fontsize=FS_O - 1)
    n = err.loc[err["run"] == "central"].groupby("level")["unit"].nunique()
    h = [Line2D([], [], marker="o", ls="-", lw=2.0, color=c, markeredgecolor="white", markersize=9,
                label=f"{name} (n = {int(n.get(lv, 0))})") for lv, name, c, _ in LEVELS]
    h.append(Line2D([], [], color=MUTED, lw=0.9, ls="--", label="central run (median)"))
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=FS_O, frameon=False, bbox_to_anchor=(0.5, 0.012))
    fig.text(0.5, 0.0, NOTE + " Dot = median of units, bar = 25–75 %.", ha="center", va="top",
             fontsize=FS_O - 1, color=INK)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Figure → {out}")
    return out
