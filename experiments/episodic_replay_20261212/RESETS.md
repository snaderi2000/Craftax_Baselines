# Native Craftax replay • on-demand world resets

Use this source directory for future native replay studies. It adapts the key handling from commit `4779f84` (November 26, 2026, packed wide SRU) for one GRU trainer per GPU. The earlier optimized code generated resets in groups of eight. This version uses the exact count of finished environments.

## Training scope

- `experiments/train_200m.py` covers uniform, raw surprise, action-dependent and meta-learned replay.
- `experiments/train_followup.py` covers the fixed movement quota and learnable surprise.
- `experiments/train_clean.py` supports the earlier pilot selectors.

All three trainers explicitly activate `on_demand_resets=True`. Each records `"world_reset": "on_demand"` in its output recipe. They use the original standard-reset seeds, 1,345-value inputs and −2 death cost. For a new experiment, snapshot the directory before dispatch. Use the study controller’s GPU locks, fresh output paths, source fingerprints, matching seeds and a short checkpoint-reload test before full training. Existing experiment snapshots stay unchanged. The top-level generic trainer and other branches are outside this change.

## Behavior

The initial reset creates one world per lane. Each later step retains the original batch and lane random-key splits. A JAX loop generates one replacement for each finished lane, including timeouts. Its trip count is the sum of completion flags. The index array has static length but only real indices enter the loop. A step without completions creates no worlds. For nine completions the loop generates nine worlds. It never selects from a shared reset pool. Observations, history and environment state reset together. The reward, terminal replay observation and episode log refer to the transition just taken.

Advancing a live PPO runner bypasses the initial network and world setup. The wrapper is for single-device native replay with standard Threefry keys. It rejects an extra outer vmap, a second autoreset wrapper, and incompatible training settings. The existing generic batch wrappers are unchanged.

## Verification

Run from this directory in the study’s original JAX environment. CPU checks are independent of the running GPU studies.

```bash
PY="$HOME/miniconda3/envs/jax-v100-cuda12/bin/python"
export CUDA_VISIBLE_DEVICES="" JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 WANDB_MODE=disabled
"$PY" -B -m unittest -v test_on_demand test_clean_search test_clean_replay test_rnn_death_penalty.RNNDeathPenaltyTests.test_death_cost_and_timeout_exemption test_followup_replay test_meta_replay test_action_dependent
"$PY" -B bench_exact.py --samples 8 --out ../new-reset-timing.json
"$PY" -B check_native_update.py
"$PY" -B profile_reset.py --shape-check
```

The GPU benchmark is opt-in and unscheduled. On Darnassus, `bash check_gpu.sh GPU_INDEX /absolute/new/output/directory` first checks the research queue, GPU lock and memory. It compares real reset outputs and runs two short, disposable training benchmarks. It does not restart existing training. The benchmark sets the planning ramp fully on, begins with fresh weights and uses ten warmup and 96 timed updates. Compare final hashes and repeat in both orders before drawing performance conclusions. A matching CPU test does not establish GPU performance or numerical parity.
