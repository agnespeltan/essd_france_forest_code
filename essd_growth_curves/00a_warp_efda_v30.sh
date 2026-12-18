#!/usr/bin/env bash
# Reproject the EFDA v3.0 France rasters (EPSG:3035) onto the 30 m Lambert-93 TFV grid.
# Agent and severity stacks go through the same warp (nearest, default 0.125 px error), so
# their pixels match one to one. Outputs go next to the other disturbance rasters.
#   bash 00a_warp_efda_v30.sh SRC_DIR FEATURES_ROOT
# SRC_DIR: folder of the EFDA v3.0 France rasters; FEATURES_ROOT: the config's features_root.
set -euo pipefail
if [ $# -ne 2 ]; then
  echo "usage: bash $0 SRC_DIR FEATURES_ROOT" >&2
  exit 2
fi
SRC=$1
FEAT=$2
REF=$FEAT/Foret_30m/BD_Foret_TFVnum_30m_valideNR.tif   # target grid and CRS
OUT=$FEAT/Disturbances_30m
SRS=$(mktemp --suffix=.wkt); trap 'rm -f "$SRS"' EXIT
gdalsrsinfo -o wkt "$REF" > "$SRS"
TE=$(python3 - "$REF" <<'EOF'
import json, subprocess, sys
info = json.loads(subprocess.check_output(["gdalinfo", "-json", sys.argv[1]]))
x0, dx, _, y0, _, dy = info["geoTransform"]; w, h = info["size"]
print(x0, y0 + h * dy, x0 + w * dx, y0)
EOF
)
warp() {  # src dst
  gdalwarp -q -overwrite -t_srs "$SRS" -te $TE -tr 30 30 -r near \
    -multi -wo NUM_THREADS=8 -wm 4096 -co NUM_THREADS=8 -co COMPRESS=LZW -co TILED=YES -co BIGTIFF=YES \
    "$1" "$2.tmp.tif"
  mv "$2.tmp.tif" "$2"
  echo "done $(date +%T): $2"
}
warp "$SRC/disturbance_agent_france_v30.tif"    "$OUT/disturbance_agent_1985_2024_france_L93_30m.tif" &
warp "$SRC/disturbance_severity_france_v30.tif" "$OUT/disturbance_severity_1985_2024_france_L93_30m.tif" &
wait
