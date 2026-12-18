#!/usr/bin/env bash
# Build the two published age maps on this machine, then the IGN validation:
#   01 disturbance year → 02 stand (+ stand_gami, species_corrected_gami) → 03 native q → 04 1 km block q → 05 biomass age → 06 biomass std → 07 → 08
# --sensitivity also builds biomass_qcell (s1, 05, 06 --map biomass_qcell) and biomass_q1 (05, 06 --map biomass_q1) before 07.
# --window ROW COL H W runs 02–06 on a test window (01, 07 and 08 are skipped).
# SKIP_WEIGHTS=0 also runs 00 (GRECO weights).
set -euo pipefail
cd "$(dirname "$0")"

CONFIG="${CONFIG:-./config.yaml}"
if [[ ! -f "$CONFIG" ]]; then
  echo "Missing $CONFIG — copy config.example.yaml and edit paths:"
  echo "  cp config.example.yaml config.yaml"
  exit 1
fi
SENS=0
ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sensitivity) SENS=1; shift ;;
    --window) ARGS+=("$1" "$2" "$3" "$4" "$5"); shift 5 ;;
    *) echo "unknown argument $1"; exit 1 ;;
  esac
done
PY="${PYTHON:-python3}"
run() { echo "=== $* ($(date +%T))"; "$PY" "$@" --config "$CONFIG"; }

if [[ "${SKIP_WEIGHTS:-1}" != "1" ]]; then run 00_build_greco_weights.py; fi
[[ ${#ARGS[@]} -eq 0 ]] && run 01_materialize_disturbance_year.py
run 02_build_stand_age.py "${ARGS[@]}"
run 03_build_gami_q_native.py "${ARGS[@]}"
run 04_build_q_blocks.py "${ARGS[@]}"
run 05_build_inversion_age.py "${ARGS[@]}"
run 06_build_inversion_sd.py "${ARGS[@]}"
if [[ $SENS == 1 ]]; then
  run s1_shrink_cell_q.py "${ARGS[@]}"
  for m in biomass_qcell biomass_q1; do
    run 05_build_inversion_age.py --map "$m" "${ARGS[@]}"
    run 06_build_inversion_sd.py --map "$m" "${ARGS[@]}"
  done
fi
[[ ${#ARGS[@]} -eq 0 ]] && run 07_validate_age_maps_ign.py && run 08_figures.py
echo "=== done ($(date +%T))"
