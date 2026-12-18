"""Output filename helpers."""

from __future__ import annotations


def weight_filename(greco_id: str) -> str:
    return f"greco_{greco_id}_weights.tif"
