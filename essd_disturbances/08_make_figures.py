#!/usr/bin/env python3
"""Join trends+severity and write the disturbance figures (Fig. 4–5, SI7–SI11, SI14).

Plotting lives in ``lib/figures/fig_disturbances.py``; every input path and
``year_start`` come from the config. η² is computed only by ``07_compute_variance.py``.

Example::

  python3 08_make_figures.py --config config.yaml
  python3 08_make_figures.py --prepare-only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lib.config import load_config
from lib.figures.fig_annual_series import write_example_series
from lib.figures.fig_disturbances import run_figures
from lib.figures.prepare_table import write_figure_table
from lib.levels import normalize_level_mode
from lib.trends.national import national_period_se

_REQUIRED_FOR_FIGURES = ("figure_dir", "ser_shapefile", "france_outline_shapefile",
                         "kowalski_loss_csv", "kowalski_grid_shp", "year_start")


def run(
    cfg: dict,
    *,
    prepare_only: bool = False,
    skip_prepare: bool = False,
    config_name: str = "config.yaml",
) -> Path | None:
    """Write the joined figure table, then the figures. Returns the figure dir."""
    out_dir = Path(cfg["output_dir"]).expanduser()
    table_name = cfg.get("outputs", {}).get(
        "figure_table", "disturbance_trends_for_figures.csv"
    )
    table_path = out_dir / table_name

    if not skip_prepare:
        table_path = write_figure_table(cfg, out_name=table_name)
        print(f"Wrote figure table: {table_path} ({table_path.stat().st_size / 1e6:.2f} MB)")
    elif not table_path.is_file():
        raise FileNotFoundError(
            f"Joined table not found: {table_path}\n"
            "Run without --skip-prepare first."
        )

    if prepare_only:
        return None

    missing = [k for k in _REQUIRED_FOR_FIGURES if not cfg.get(k)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} in {config_name}")
    fig_dir = Path(cfg["figure_dir"]).expanduser()

    series_se = national_period_se(cfg)
    se_path = out_dir / cfg.get("outputs", {}).get("national_series_se", "disturbance_national_series_se.csv")
    series_se.to_csv(se_path, index=False)
    print(f"National period-mean SE from the annual series → {se_path}")
    print(series_se.round(4).to_string(index=False))

    print(f"Plotting from {table_path}")
    print(f"  figures → {fig_dir}")
    out = run_figures(
        table_path,
        fig_dir,
        year_start=int(cfg["year_start"]),
        year_end=int(cfg["year_end"]),
        ser_shapefile=cfg["ser_shapefile"],
        france_outline_shp=cfg["france_outline_shapefile"],
        kowalski_loss_csv=cfg["kowalski_loss_csv"],
        kowalski_grid_shp=cfg["kowalski_grid_shp"],
        level_mode=normalize_level_mode(cfg.get("level_mode")),
        national_rate_rel_se=dict(zip(series_se["agent"], series_se["rel_se"])),
    )
    trends_csv = out_dir / cfg.get("outputs", {}).get("trends", "disturbance_trends.csv")
    print(f"SI14 raw annual series vs fitted values → {write_example_series(cfg, trends_csv, fig_dir)}")
    print(f"Done. Figures in {out}")
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    p.add_argument(
        "--figure-dir",
        type=Path,
        default=None,
        help="PNG output dir (default: figure_dir in the config)",
    )
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only write the joined CSV; do not plot",
    )
    p.add_argument(
        "--skip-prepare",
        action="store_true",
        help="Reuse existing joined CSV under output_dir",
    )
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.figure_dir is not None:
        cfg["figure_dir"] = str(args.figure_dir)
    run(
        cfg,
        prepare_only=args.prepare_only,
        skip_prepare=args.skip_prepare,
        config_name=str(args.config),
    )


if __name__ == "__main__":
    main()
