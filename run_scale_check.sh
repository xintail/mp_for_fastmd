#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "$0")" && pwd)
export PYTHONPATH="${FASTMD_REPO_ROOT:-$PWD/fastmd}:${PYTHONPATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
DATA_ROOT=${FASTMD_DATA_ROOT:-$PWD/data}
OUT=${OUT_DIR:-$ROOT/results/scale/$(hostname)_$(date +%Y%m%d_%H%M%S)}
echo "结果目录：$OUT"
exec python -u "$ROOT/scale_tasks_run.py" \
  --data "$DATA_ROOT/disp_scale64" --model "$DATA_ROOT/pretrained/mace/mace-small.model" \
  --sizes 1 16 64 --slots 32 --repeat 3 --warmup 3 --steady 10 --generic --replay \
  --neb-tol-mev 0.1 --phonon-tol-thz 0.01 --out "$OUT" "$@"
