"""Stratum keys shared by all steps: SER codes, GRECO letters, agent labels."""

from __future__ import annotations

import numpy as np
import pandas as pd

_AGENT_LABELS = {
    "1": "natural", "1.0": "natural", "2": "natural", "2.0": "natural",
    "3": "harvest", "3.0": "harvest",
    "unplanned": "natural", "natural": "natural", "harvest": "harvest",
}


def ser_code_to_num(code: object) -> float:
    """IGN SER code ``A11`` → numeric ``111`` (NaN if missing)."""
    if pd.isna(code) or not str(code).strip():
        return np.nan
    s = str(code).strip()
    return float((ord(s[0].upper()) - ord("A") + 1) * 100 + int(s[1:]))


def greco_of_ser(ser: pd.Series) -> pd.Series:
    """Numeric SER (``111``) → GRECO letter (``A``); None if missing."""
    num = pd.to_numeric(ser, errors="coerce")
    return num.map(lambda s: chr(64 + int(s) // 100) if pd.notna(s) and s >= 100 else None)


def normalize_agent(series: pd.Series) -> pd.Series:
    """Agent codes / labels → ``harvest`` or ``natural``."""
    a = series.astype(str).str.lower().str.strip()
    return a.map(_AGENT_LABELS).fillna(a)
