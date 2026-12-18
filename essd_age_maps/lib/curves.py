"""Growth-curve tables, TFV recoding and GRECO ids (shared by the GAMI q pipeline)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd

from lib.config import growth_curves_path


LANDES_SER = 621  # TFV 0 is conifer (51) in the Landes SER, mixed broadleaf (100) elsewhere (bookkeeping rule)

# TFV → group as in essd_growth_curves (lib/constants.py TFV_GROUP; copied, that package is frozen):
# 0 pure deciduous, 1 mixed deciduous, 2 pure conifers, 3 mixed conifers
TFV_GROUP = {1: 0, 6: 0, 9: 0, 10: 0, 14: 0, 19: 0, 49: 0, 100: 1, 111: 1, 310: 1, 401: 1, 403: 1,
             51: 2, 52: 2, 53: 2, 57: 2, 58: 2, 61: 2, 63: 2, 64: 2, 81: 2, 91: 2,
             80: 3, 90: 3, 200: 3, 222: 3, 320: 3, 402: 3}
TFV_CONIFER = frozenset(c for c, g in TFV_GROUP.items() if g >= 2)


def tfv_codes(tfv: np.ndarray, tfv_nodata, ser: np.ndarray | None = None) -> np.ndarray:
    """TFV recoding of the curves (0 → 100, or 51 in SER 621; 400 → 401); −1 where invalid."""
    t = tfv.astype(np.int32).copy()
    bad = np.zeros(t.shape, bool) if tfv_nodata is None else (t == tfv_nodata)
    if ser is not None:
        t[(t == 0) & (ser == LANDES_SER)] = 51
    t[t == 0] = 100
    t[t == 400] = 401
    bad |= (t <= 0) | (t >= 500)
    t[bad] = -1
    return t


def tfv_fallback(code: int) -> int:
    """TFV whose curve is used when ``code`` has none in a GRECO (100 broadleaf, 200 conifer)."""
    return 100 if code < 50 or code in (310, 111) else 200


def list_greco_ids(cfg: dict[str, Any]) -> list[str]:
    """GRECO ids from the shapefile (sorted)."""
    gdf = gpd.read_file(Path(cfg["greco_shapefile"]).expanduser())
    for col in ("ser_num", "GRECO", "square_id"):
        if col in gdf.columns:
            return [str(x) for x in sorted(gdf[col].unique())]
    raise ValueError("Shapefile needs GRECO / ser_num / square_id column")


def linear_term(row, quantile: int) -> float:
    """d of the CR + linear form a(1 − e^(−bt))^c + d·t (curve_form ``cr_linear``); 0 for plain CR.

    A CSV without ``curve_form`` is plain CR. Any other form (e.g. korf) is refused: the age map would
    invert a different curve than the one fitted."""
    form = str(row.get("curve_form", "cr")).strip().lower()
    if form in ("cr", "", "nan"):
        return 0.0
    if form == "cr_linear":
        d = float(row[f"d_{quantile}"])
        if not np.isfinite(d) or d < 0:
            raise ValueError(f"TFV {row['TFV']} GRECO {row['greco']}: cr_linear with d_{quantile} = {d}")
        return d
    raise ValueError(f"TFV {row['TFV']} GRECO {row['greco']}: curve_form {form!r} not supported")


@lru_cache(maxsize=4)
def _read_curves(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"TFV": str, "greco": str})
    return df.loc[df["TFV"] != "forest"].reset_index(drop=True)


def curves_df(cfg: dict[str, Any]) -> pd.DataFrame:
    """The curves CSV without its all-forest rows (TFV, greco as str), read once per path."""
    return _read_curves(str(growth_curves_path(cfg)))


def _rows(cfg, gids):
    """(GRECO index, TFV code, row) for the curve rows of the GRECOs in ``gids``."""
    gi = {str(g): i for i, g in enumerate(gids)}
    for _, r in curves_df(cfg).iterrows():
        if r["greco"] in gi:
            yield gi[r["greco"]], int(r["TFV"]), r


def column_table(cfg: dict[str, Any], gids: list[str], column: str, max_code: int = 512):
    """One numeric column of the curves CSV as an array GRECO × TFV code (NaN where there is no row)."""
    out = np.full((len(gids), max_code), np.nan)
    if column in curves_df(cfg):
        for gi, code, r in _rows(cfg, gids):
            out[gi, code] = float(r[column])
    return out


def curve_tables(cfg: dict[str, Any], gids: list[str], quantile: int = 50, max_code: int = 512):
    """Curve parameters (a, b, c, d) of S(t) = a(1 − e^(−bt))^c + d·t as arrays GRECO × TFV code
    (d = 0 for plain CR; NaN where the TFV × GRECO pair has no curve)."""
    out = np.full((4, len(gids), max_code), np.nan)
    for gi, code, r in _rows(cfg, gids):
        out[:, gi, code] = (float(r[f"a_{quantile}"]), float(r[f"b_{quantile}"]), float(r[f"c_{quantile}"]),
                            linear_term(r, quantile))
    return out[0], out[1], out[2], out[3]


def delta_g_lut(cfg: dict[str, Any], size: int = 512) -> np.ndarray:
    """Δ_G (yr) per TFV code (column delta_G, median over GRECOs; 0 where none): shift aligning GAMI on
    stand-replacing EFDA ages, i.e. GAMI age + Δ_G is on the curves' age axis."""
    df, lut = curves_df(cfg), np.zeros(size)
    if "delta_G" in df:
        for t, v in df.groupby("TFV")["delta_G"].median().items():
            lut[int(t)] = v if np.isfinite(v) else 0.0
    return lut
