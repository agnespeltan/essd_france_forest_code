"""Parallel SER polygon job runner."""

from __future__ import annotations

import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

import pandas as pd


def run_polygon_jobs(
    *,
    worker: Callable[..., pd.DataFrame],
    jobs: list[dict[str, Any]],
    workers: int,
    output_path: Path,
    desc: str,
    split_col: str | None = None,
    split_paths: dict[Any, Path] | None = None,
) -> Path:
    """Run per-polygon workers and write one parquet.

    With ``split_col``, rows are written to ``split_paths[value]`` by the value of that
    column (dropped from the output), one parquet per value; ``output_path`` is ignored.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frames: list[pd.DataFrame] = []
    total = len(jobs)
    print(f"{desc}: {total} polygons, workers={workers}", flush=True)

    if total == 0:
        _write(pd.DataFrame(), output_path, desc)
        return output_path

    if workers <= 1 or total == 1:
        for i, job in enumerate(jobs, start=1):
            df = worker(**job)
            if df is not None and not df.empty:
                frames.append(df)
            if i % 10 == 0 or i == total:
                print(f"{desc}: {i}/{total}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(worker, **job): idx for idx, job in enumerate(jobs)}
            done = 0
            for future in as_completed(futures):
                df = future.result()
                if df is not None and not df.empty:
                    frames.append(df)
                done += 1
                if done % 10 == 0 or done == total:
                    print(f"{desc}: {done}/{total}", flush=True)

    if not frames:
        result = pd.DataFrame()
    else:
        result = pd.concat(frames, ignore_index=True)
        if "TFV" in result.columns:
            result["TFV"] = result["TFV"].astype(str)
    del frames

    if split_col is None:
        _write(result, output_path, desc)
    else:
        for key, path in split_paths.items():
            part = result[result[split_col] == key] if split_col in result.columns else result
            _write(part.drop(columns=[split_col], errors="ignore").reset_index(drop=True),
                   Path(path), desc)
    gc.collect()
    return output_path


def _write(df: pd.DataFrame, path: Path, desc: str) -> None:
    """Write to a temp file and replace only on success (a crash keeps the old output)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(path)
    print(f"{desc}: wrote {len(df)} rows → {path}", flush=True)
