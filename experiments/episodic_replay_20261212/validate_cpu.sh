#!/usr/bin/env bash
# Allocate a fresh scratch directory, with no access to GPUs or any study queue.
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
PY="${PYTHON:-$HOME/miniconda3/envs/jax-v100-cuda12/bin/python}"
scratch=$(mktemp -d "${TMPDIR:-/tmp}/craftax-episodic.XXXXXXXX")
printf 'Writing validation evidence in %s\n' "$scratch"
"$PY" -m unittest discover -v 2>&1 | tee "$scratch/tests.log"
"$PY" check_episodic.py --stream "$scratch/test_stream" 2>&1 | tee "$scratch/integration.log"
"$PY" -m experiments.offline_episodic --data "$scratch/test_stream" --out "$scratch/comparison" 2>&1 | tee "$scratch/offline.log"
