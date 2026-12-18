#!/usr/bin/env python3
"""Sensitivity of severity to the windows, the before-cohort clean filter, the statistic
and a ΔNBR (stand-replacing) filter on both cohorts.

For each (before_range, after_range, before_clean_years) variant, and for each ΔNBR
threshold (``--dnbr``; published windows, default clean filter), rebuild the AGB stats
(03) and severity (04) under variant file names in output_dir. Then write national
severity per agent and per statistic (``median_q05``, ``mean_q05``, ``mean``; read from
the ``<column>_<stat>`` columns of each run, no extra 03), weighted by disturbed area in
2020 (rate × forest area, from the trends CSV of 02), to ``severity_sensitivity.csv``.

ΔNBR: 00 builds the ΔNBR of each pixel's latest event up to 2024 from the EFDA severity
stack (``rasters.dnbr_stack``). Both cohorts are restricted to stand-replacing events
(ΔNBR >= thr), so the rows give a matched stand-replacing severity.
``share_before_dropped_dnbr`` / ``share_after_dropped_dnbr`` are the shares of cohort
pixels removed by the threshold.

The rasters are read once per SER into a pixel cache (``sens_pixel_cache``, shared with
03 and rebuilt automatically when an input raster changes); each variant is computed from
it. ``--no-cache`` re-reads the rasters for every variant (slow; to check the cache). ``--tfv`` adds rows restricted to those TFV codes (e.g. spruce/fir, to
see how much of the natural signal comes from the 2018–2022 bark-beetle years).

Example::

  python3 06_severity_sensitivity.py --workers 8
  python3 06_severity_sensitivity.py --tfv 61 63 --max-polygons 3
  python3 06_severity_sensitivity.py --clean-years 20 --dnbr 0.10 0.27 0.44
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import load_config, output_path
from lib.constants import AGENT_MAP_STRING
from lib.raster.agb_cache import (
    SENSITIVITY_WINDOWS,
    build_stats_from_cache,
    default_cache_years,
    ensure_pixel_cache,
    window_years,
)
from lib.raster.agb_stats import build_agb_stats
from lib.severity.agb_loss import SEVERITY_STATS
from lib.severity.pipeline import compute_severity

CARBON_FRACTION = 0.475

DEFAULT_DNBR = (0.10, 0.27, 0.44)  # ΔNBR thresholds (positive = loss) on both cohorts


def _national(sev: pd.DataFrame, trends: pd.DataFrame, tfvs: list[str] | None) -> pd.DataFrame:
    """National severity per agent × statistic, weighted by disturbed area in 2020."""
    keys = ["TFV", "ser", "agent"]
    tr = trends[keys + ["disturbance_rate_2020", "total_area"]].copy()
    for df in (sev, tr):
        df["TFV"] = df["TFV"].astype(str)
        df["ser"] = pd.to_numeric(df["ser"], errors="coerce")
    m = sev.merge(tr, on=keys, how="inner")
    if tfvs:
        m = m.loc[m["TFV"].isin(tfvs)]
    m["w"] = m["disturbance_rate_2020"].clip(lower=0) * m["total_area"]
    rows = []
    for agent, g in m.groupby("agent"):
        w = g["w"].to_numpy(dtype=float)
        if w.sum() <= 0:
            continue
        shift = (g["mean_before"] - g["mean_after"]).to_numpy(dtype=float)
        ok = np.isfinite(shift)  # gap-filled and structural-zero rows have no cohort means
        w_shift = np.where(ok, w, 0.0)
        for stat in SEVERITY_STATS:
            col = f"agb_lost_{stat}"
            if col not in g.columns:
                continue
            rows.append({
                "agent": agent,
                "severity_stat": stat,
                "severity_mgc_ha": CARBON_FRACTION * float(np.average(g[col], weights=w)),
                "relative_severity_pct": float(np.average(g[f"relative_agb_lost_{stat}"], weights=w)),
                "share_gap_filled": float(np.average(g["gap_filled"] > 0, weights=w)),
                # National shift: area-weighted mean of the per-stratum shift (before − after)
                "shift_agb_mg_ha": float(np.average(shift[ok], weights=w_shift[ok])) if w_shift.sum() > 0 else np.nan,
                "shift_mgc_ha": CARBON_FRACTION * float(np.average(shift[ok], weights=w_shift[ok])) if w_shift.sum() > 0 else np.nan,
            })
    return pd.DataFrame(rows)


def _stratum_shift(sev: pd.DataFrame, tfvs: list[str] | None) -> pd.DataFrame:
    """Per stratum (agent × TFV × SER): shift = mean AGB before − mean AGB after, and severity.

    Observed strata only (gap_filled 0). ``shift_agb_mg_ha`` is the raw change in mean AGB
    between the two cohorts; ``severity_mgc_ha`` is the published mean_q05 severity.
    """
    d = sev.loc[pd.to_numeric(sev["gap_filled"], errors="coerce").fillna(1).eq(0)].copy()
    d["TFV"] = d["TFV"].astype(str)
    if tfvs:
        d = d.loc[d["TFV"].isin(tfvs)]
    d["shift_agb_mg_ha"] = d["mean_before"] - d["mean_after"]
    d["severity_mgc_ha"] = CARBON_FRACTION * d["agb_lost_mean_q05"]
    return d[["agent", "TFV", "ser", "GRECO", "mean_before", "mean_after",
              "shift_agb_mg_ha", "severity_mgc_ha", "n_before", "n_after"]]


def _dnbr_dropped_share(agb_stats_path: Path, ranges: dict[str, str]) -> pd.DataFrame:
    """Share of cohort pixels removed by the ΔNBR threshold, per agent and cohort."""
    st = pd.read_parquet(agb_stats_path)
    st = st.loc[st["TFV"].astype(str) != "Forest"]
    out = None
    for name, label in ranges.items():
        col = f"share_{name}_dropped_dnbr"
        g = st.loc[st["year_range"] == label]
        if "n_dropped_dnbr" not in g.columns or g.empty:
            continue
        g = g.groupby("agent_class")[["count", "n_dropped_dnbr"]].sum()
        share = g["n_dropped_dnbr"] / (g["count"] + g["n_dropped_dnbr"])
        part = pd.DataFrame({
            "agent": [AGENT_MAP_STRING.get(str(a).lower(), a) for a in share.index],
            col: share.to_numpy(),
        })
        out = part if out is None else out.merge(part, on="agent", how="outer")
    return out if out is not None else pd.DataFrame(columns=["agent"])


def run(
    base: dict,
    *,
    clean_years: list[int] = (0, 20),
    tfv: list[str] | None = None,
    max_polygons: int | None = None,
    dnbr: list[float] = DEFAULT_DNBR,
    windows: list[tuple[str, str]] | None = None,
    out_name: str = "severity_sensitivity.csv",
    use_cache: bool = True,
    rebuild_cache: bool = False,
) -> Path:
    """Rebuild 03 + 04 per window / clean-filter / ΔNBR variant; write severity_sensitivity.csv."""
    trends_path = output_path(base, "trends")
    if not trends_path.is_file():
        raise FileNotFoundError(f"Run 02_fit_trends.py first: {trends_path}")
    trends = pd.read_csv(trends_path)

    win = list(windows) if windows else list(SENSITIVITY_WINDOWS)
    variants = [(b, a, c, None) for b, a in win for c in clean_years]
    ref_before, ref_after = str(base["before_range"]), str(base["after_range"])
    ref_clean = int(base.get("before_clean_years", 20))
    variants += [(ref_before, ref_after, ref_clean, float(t)) for t in dnbr]

    out_rows, shift_rows = [], []
    if use_cache:
        cache_years = sorted(set(default_cache_years(base)) | set(window_years(win)))
        cache_dir = ensure_pixel_cache(base, cache_years, max_polygons=max_polygons,
                                       rebuild=rebuild_cache)
    for before, after, clean, thr in variants:
        tag = f"b{before}_a{after}_c{clean}".replace("-", "")
        if thr is not None:
            tag += f"_dnbr{int(round(thr * 100)):02d}"
        cfg = copy.deepcopy(base)
        cfg["before_range"], cfg["after_range"] = before, after
        cfg["before_clean_years"] = clean
        cfg["severity_min_dnbr"] = thr
        cfg["outputs"] = dict(cfg["outputs"])
        cfg["outputs"]["agb_stats"] = f"sens_agb_stats_{tag}.parquet"
        cfg["outputs"]["severity"] = f"sens_severity_{tag}.csv"
        print(f"--- {tag}", flush=True)
        if use_cache:
            stats_path = build_stats_from_cache(
                cfg, cache_dir=cache_dir, before_range=before, after_range=after,
                clean_years=clean, min_dnbr=thr, out=output_path(cfg, "agb_stats"),
            )
            cfg["agb_stats_parquet"] = str(stats_path)  # read by compute_severity
        else:
            stats_path = build_agb_stats(cfg, max_polygons=max_polygons)
        sev = pd.read_csv(compute_severity(cfg))
        dropped = (
            _dnbr_dropped_share(Path(stats_path), {"before": before, "after": after})
            if thr is not None else None
        )
        shift = _stratum_shift(sev, None)
        shift.insert(0, "min_dnbr", np.nan if thr is None else thr)
        shift.insert(0, "before_clean_years", clean)
        shift.insert(0, "after_range", after)
        shift.insert(0, "before_range", before)
        shift_rows.append(shift)
        for subset, tfvs in (("all", None), ("tfv_subset", tfv)):
            if subset == "tfv_subset" and not tfvs:
                continue
            nat = _national(sev, trends, tfvs)
            if dropped is not None:
                nat = nat.merge(dropped, on="agent", how="left")
            else:
                nat["share_before_dropped_dnbr"] = 0.0
                nat["share_after_dropped_dnbr"] = 0.0
            nat.insert(0, "subset", subset if not tfvs else "+".join(tfvs))
            nat.insert(0, "min_dnbr", np.nan if thr is None else thr)
            nat.insert(0, "before_clean_years", clean)
            nat.insert(0, "after_range", after)
            nat.insert(0, "before_range", before)
            out_rows.append(nat)

    out = Path(base["output_dir"]).expanduser() / out_name
    table = pd.concat(out_rows, ignore_index=True)
    table.to_csv(out, index=False)
    print(table.to_string(index=False))
    print(f"Wrote {out}")
    shifts = pd.concat(shift_rows, ignore_index=True)
    shift_out = Path(base["output_dir"]).expanduser() / out_name.replace(".csv", "_shift_by_stratum.csv")
    shifts.to_csv(shift_out, index=False)
    print(f"Wrote {shift_out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--max-polygons", type=int, default=None)
    p.add_argument("--clean-years", type=int, nargs="*", default=[0, 20],
                   help="before_clean_years for the window variants (none to skip them)")
    p.add_argument("--windows", nargs="*", default=None,
                   help="Only these before:after pairs, e.g. 2021-2021:2019-2019 (default: all)")
    p.add_argument("--no-cache", action="store_true",
                   help="Rebuild the rasters for every variant (slow; for checking the cache)")
    p.add_argument("--rebuild-cache", action="store_true", help="Rewrite the pixel cache first")
    p.add_argument("--out", default="severity_sensitivity.csv", help="Output CSV name in output_dir")
    p.add_argument("--tfv", nargs="*", default=None, help="Extra rows restricted to these TFVs")
    p.add_argument("--dnbr", type=float, nargs="*", default=list(DEFAULT_DNBR),
                   help="ΔNBR thresholds for both cohorts (needs rasters.dnbr_stack and 00; none to skip)")
    args = p.parse_args()

    base = load_config(args.config)
    if args.workers is not None:
        base["workers"] = args.workers
    windows = [tuple(w.split(":")) for w in args.windows] if args.windows else None
    run(base, clean_years=args.clean_years, tfv=args.tfv, max_polygons=args.max_polygons,
        dnbr=args.dnbr or [], windows=windows, out_name=args.out,
        use_cache=not args.no_cache, rebuild_cache=args.rebuild_cache)


if __name__ == "__main__":
    main()
