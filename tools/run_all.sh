#!/usr/bin/env bash
# Run programs end-to-end on Linux / WSL2.
#   bash tools/run_all.sh smoke 1 2 4 5 6     -> runs each program_XX.py as a script (quick check)
#   bash tools/run_all.sh demo  1 2 4 5 6     -> builds + executes each notebook, then captures screenshots
# Environment: PY (python of the venv, default ~/dl-venv/bin/python), DL_DATA_DIR (dataset cache).
set -uo pipefail
MODE="$1"; shift
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PY:-$HOME/dl-venv/bin/python}"
export DL_RUN_MODE="$MODE" DL_DATA_DIR="${DL_DATA_DIR:-$HOME/dl-data}" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
mkdir -p "$ROOT/logs"
for N in "$@"; do
  NN=$(printf "%02d" "$N")
  DIR=$(ls -d "$ROOT"/Program_${NN}_*)
  LOG="$ROOT/logs/program_${NN}_${MODE}.txt"
  START=$(date +%s)
  RUNPY="$PY"; KERNEL=python3
  if [ "$N" = "3" ]; then   # Program 3 uses TensorFlow, installed in its own venv (CUDA libraries differ)
    RUNPY="${PY_TF:-$HOME/tf-venv/bin/python}"; KERNEL=tf
  fi
  if [ "$MODE" = "smoke" ]; then
    (cd "$DIR" && "$RUNPY" "program_${NN}.py") > "$LOG" 2>&1
  else
    unset MPLBACKEND
    DL_KERNEL="$KERNEL" "$RUNPY" "$ROOT/tools/run_program.py" "$N" > "$LOG" 2>&1
  fi
  STATUS=$?
  echo "PROGRAM $NN mode=$MODE exit=$STATUS time=$(( $(date +%s) - START ))s log=$LOG"
  if [ $STATUS -ne 0 ]; then tail -30 "$LOG"; fi
done
