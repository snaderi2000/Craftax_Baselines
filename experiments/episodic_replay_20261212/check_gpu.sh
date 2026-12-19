#!/usr/bin/env bash
# Check on a free V100. Never insert this test into a running comparison.
set -euo pipefail
cd "$(dirname "$0")"
gpu=${1:?Choose a GPU}
output=${2:?Choose a fresh, absolute output folder}
[[ "$gpu" =~ ^[0-9]+$ && "$output" = /* && ! -e "$output" ]] || exit 2
queue=../../concept_mapping/runs/native_replay_followups_20261212
if [[ -e "$queue/plan.json" && ! -e "$queue/finished.json" ]]; then
  echo 'The research queue is active. No benchmark launched.' >&2
  exit 3
fi
exec 9>>"/tmp/craftax-ppo-evaluation-gpu${gpu}.lock"
flock -n 9 || { echo 'Device busy' >&2; exit 4; }
mem=$(nvidia-smi --query-gpu=memory.used -i "$gpu" --format=csv,noheader,nounits)
[[ "$mem" =~ ^[0-9]+$ && "$mem" -lt 100 ]] || { echo 'Device in use' >&2; exit 5; }
PY=${PY:-"$HOME/miniconda3/envs/jax-v100-cuda12/bin/python"}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WANDB_MODE=disabled PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="$gpu" XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda
export XLA_FLAGS=--xla_gpu_autotune_level=0 CRAFTAX_BENCH_LOCK=held
mkdir "$output"
timeout 1200 "$PY" -B bench_exact.py --out "$output/env.json"
for mode in original on_demand; do
  timeout 1200 "$PY" -B profile_reset.py --mode "$mode" --samples 96 --out "$output/$mode.json"
done
"$PY" - "$output" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1])
a,b=[json.loads((root/(name+'.json')).read_text()) for name in ('original','on_demand')]
if a['final_state_sha256']!=b['final_state_sha256']:raise SystemExit('Different final states. Inspect before adoption.')
print('Total throughput ratio',b['steps_per_second']/a['steps_per_second'])
PY
