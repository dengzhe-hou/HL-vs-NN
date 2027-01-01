#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/.."
mkdir -p out/cache out/tmp
exec systemd-run --user --machine="$(id -un)@.host" --wait --pipe --collect \
  -p CPUQuota=100% -p MemoryMax=3G -p MemorySwapMax=0 -p AllowedCPUs="${HL_CPU:-0}" \
  -p "WorkingDirectory=$PWD" \
  /usr/bin/env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "XDG_CACHE_HOME=$PWD/out/cache" "TMPDIR=$PWD/out/tmp" \
  /usr/bin/taskset -c "${HL_CPU:-0}" "${HL_PYTHON:-python3}" delivery.py "$@"
