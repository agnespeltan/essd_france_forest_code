"""Readers for IGN aggregated tables (inventaire-forestier.ign.fr 'calculs en ligne' exports, ';'-separated).

Only aggregated tables: no plot (PLACETTE / ARBRE) data, no plot coordinates. Area shares are taken from the
area column (national table, 20 classes) or from point counts (GRECO and species tables, 7 classes), because
IGN masks small classes as 'n.s.' in the area column of the finer breakdowns.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Stand age (calculated, CAC) classes of the national table: codes 01..20 → lower edges, last open
CAC_EDGES = [0, 5, 10, 15, 20, 25, 30, 35, 40, 50, 60, 70, 80, 100, 120, 140, 160, 180, 200, 240]
CAC_CODES = [f"{i:02d}" for i in range(1, 21)]
# CACGK (GRECO and species tables): 0-9, 10-19, …, 50-59, 60+ → 4 classes
C4_EDGES = [0, 20, 40, 60]
C4_LABELS = ["0-19", "20-39", "40-59", "60+"]
CACGK_TO_C4 = {"0": 0, "1": 0, "2": 1, "3": 1, "4": 2, "5": 2, "6": 3}


def _rows(path: Path, n: int) -> pd.DataFrame:
    """Data rows ('France;…') of an IGN export, first n fields, duplicates dropped (IGN repeats the first row)."""
    lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    rows = [l.split(";")[:n] for l in lines if l.startswith("France;")]
    return pd.DataFrame(rows).drop_duplicates()


def _num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s.astype(str).str.replace(" ", "").str.replace(",", "."), errors="coerce")


def national(path: Path) -> dict:
    """Area (kha) and 95 % CI half-width per CAC class (20 classes). 'Momentanément déboisé' (MD) is added to
    0–5 yr; 'Absence d'arbres mesurés' (AA) and 'Non défini' are returned apart (excluded from the shares)."""
    d = _rows(path, 8)  # dom, code, points, label, modality, ST, CI %, CI kha
    d = d.set_index(4)
    kha, ci = _num(d[5]), _num(d[7])
    area = kha.reindex(CAC_CODES).fillna(0).to_numpy()
    half = ci.reindex(CAC_CODES).fillna(0).to_numpy()
    area[0] += float(kha.get("MD", 0.0) or 0.0)
    return dict(area=area, ci=half, edges=CAC_EDGES, excluded={"no measured trees": float(kha.get("AA", np.nan)),
                                                               "undefined": float(kha.get("(null)", np.nan))})


def by_greco(path: Path) -> pd.DataFrame:
    """Points per GRECO (rows) × 4 age classes (columns 0..3)."""
    d = _rows(path, 8)  # dom, code, GRECO name, GRECO code, points, label, modality, ST
    d = d[d[6].isin(CACGK_TO_C4)]
    d["c4"], d["pts"] = d[6].map(CACGK_TO_C4), _num(d[4]).fillna(0)
    return d.groupby([3, "c4"]).pts.sum().unstack().reindex(columns=range(4)).fillna(0).rename_axis("greco")


def by_species(path: Path) -> pd.DataFrame:
    """Points per main species (ESSD15 label; column 'conifer' from the R* codes) × 4 age classes."""
    d = _rows(path, 8)  # dom, code, points, species, species code, label, modality, ST
    d = d[d[6].isin(CACGK_TO_C4)]
    d["c4"], d["pts"] = d[6].map(CACGK_TO_C4), _num(d[2]).fillna(0)
    t = d.groupby([3, "c4"]).pts.sum().unstack().reindex(columns=range(4)).fillna(0).rename_axis("species")
    t["conifer"] = d.groupby(3)[4].first().str.startswith("R").reindex(t.index)
    return t


# CACGK classes 0..6 (0-9, …, 50-59, 60+) → age (yr) used as the class point for the area curves; 60+ at 80 yr
# as in the first version of the figures.
CACGK_AGE = {"0": 5.0, "1": 15.0, "2": 25.0, "3": 35.0, "4": 45.0, "5": 55.0, "6": 80.0}


def _area_table(path: Path, key: int, name: int) -> pd.DataFrame:
    """Area (kha) and 95 % CI half-width (kha) per (key, CACGK class); 'n.s.' classes dropped (IGN masks them)."""
    d = _rows(path, 10)
    d = d[d[6].isin(CACGK_AGE)]
    out = pd.DataFrame({"key": d[key], "name": d[name], "age": d[6].map(CACGK_AGE), "area": _num(d[7]),
                        "ci": _num(d[9])})
    return out[out.area.notna()].reset_index(drop=True)


def greco_area(path: Path) -> pd.DataFrame:
    """Rows: GRECO code (key), GRECO name, class age, area (kha), CI (kha). Production forest."""
    return _area_table(path, 3, 2)


def species_area(path: Path) -> pd.DataFrame:
    """Rows: main species label (key and name), class age, area (kha), CI (kha). Production forest."""
    return _area_table(path, 3, 3)
