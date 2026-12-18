"""Latest / previous disturbance-year maps (lib/raster/agent_stack.py) on a toy stack."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

try:
    from tests import _runner  # noqa: F401
except ImportError:
    import _runner  # noqa: F401

from lib.raster.agent_stack import materialize_latest_maps


def test_previous_year_is_second_latest():
    # 4 years (2000–2003), 32×32 (GeoTIFF tiles need multiples of 16); first row:
    # px0 disturbed 2000 & 2003, px1 only 2001, px2 never.
    stack = np.full((4, 32, 32), 255, dtype=np.uint8)
    stack[0, 0, 0] = 3
    stack[3, 0, 0] = 1
    stack[1, 0, 1] = 3
    tmp = Path(tempfile.mkdtemp(dir=os.environ.get("TMPDIR")))
    src = tmp / "stack.tif"
    with rasterio.open(
        src, "w", driver="GTiff", height=32, width=32, count=4, dtype="uint8",
        crs="EPSG:2154", transform=from_origin(0, 960, 30, 30), nodata=255,
    ) as dst:
        dst.write(stack)
    materialize_latest_maps(
        src, tmp / "year.tif", tmp / "agent.tif", first_year=2000, max_year=2003,
        block_size=16, previous_path=tmp / "prev.tif",
    )
    with rasterio.open(tmp / "year.tif") as f:
        assert f.read(1)[0, :3].tolist() == [2003, 2001, 0]
    with rasterio.open(tmp / "agent.tif") as f:
        assert f.read(1)[0, :3].tolist() == [1, 3, 255]
    with rasterio.open(tmp / "prev.tif") as f:
        assert f.read(1)[0, :3].tolist() == [2000, 0, 0]


if __name__ == "__main__":
    _runner.run(globals())
