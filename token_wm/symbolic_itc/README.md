# Symbolic ITC world model for Craftax Classic

This module learns action-conditioned dynamics from the agent's visible 7×9 crop and 22 player features. It can sample the next observation or imagine a sequence under supplied actions. Both the plain decoder and the ITC decoder use the same model weights. The PPO policy and its training loop are separate.

## Implementation

The MIT-licensed [authors' Craftax implementation](https://github.com/snu-mllab/Identifiable-Token-Correspondence/tree/4dfa22a770bfca8871ca77144c98adf8d372b79e/crafter_and_craftax) is pinned at commit `4dfa22a770bfca8871ca77144c98adf8d372b79e`. See [the paper](https://arxiv.org/abs/2605.16457) and [upstream license](LICENSE-upstream).

- `correspondence.py` copies the rotation functions from upstream `nets/world_model.py` and the greedy assignment and OTT Sinkhorn solver from `train.py`, with class references changed to module functions. The port builds the same copy, wildcard and discard costs and uses the Craftax preset’s distance coefficient 0.6, wildcard cost 0.3 and relative epsilon 1e-5. In sampled mode both decoders use matching Gumbel proposals. Only interior cells on nonterminal predictions can copy. Newly revealed borders are generated.
- Instead of visual patches or our older learned image codebooks, a cell has one of 17 terrain IDs and a four-bit creature occupancy mask. There are 63 cells and one player/action token per frame. The two grids have separate assignments, allowing an entity to move onto different terrain. Their correspondence uses local grid coordinates. It imposes a distance cost on motion, without privileged knowledge of where the player actually moves next.
- The Flax transformer uses spatial and temporal rotary positions adapted from the authors' square grid to seven rows and nine columns. Block-causal attention sees the current observation and chosen action when predicting all successor cells together. The existing `token_wm/twm` model and its image checkpoints have different input, position and output conventions.
- The model predicts inventory and vitals as 16 categorical counts, plus facing, light, sleep, signed reward and termination. With labeled training traces it also predicts observed displacement and individual achievement unlocks. Reward and light are point predictions. The input is the base 1,345 floats. The full map, simulator keys, actor hidden state and policy-only trail channels are never model inputs. A planning adapter will need to advance the SRU and its deterministic footprint and position/time features separately.

## Try it

From the repository root, use the project's JAX/Flax Python environment. Install the additional solver dependencies in that environment with `python -m pip install -r token_wm/symbolic_itc/requirements.txt`. Set `JAX_PLATFORMS=cpu` for a CPU-only test.

```sh
python -m unittest -v token_wm.symbolic_itc.test_model

python -m token_wm.symbolic_itc.train \
  --train concept_mapping/runs/observable_world_model_v2/blind_replays/seed_525810.npz \
  --valid concept_mapping/runs/observable_world_model_v2/confirmation_replays/seed_525900.npz \
  --width 64 --heads 4 --layers 2 --context 3 --batch 4 --updates 100 \
  --eval-batches 4 --horizon 5 --save /tmp/symbolic-itc.msgpack

python -m token_wm.symbolic_itc.train --load /tmp/symbolic-itc.msgpack \
  --valid concept_mapping/runs/observable_world_model_v2/confirmation_replays/seed_525900.npz \
  --horizon 5 --batch 4 --eval-batches 4
```

For the 30.35B policy itself, collect fresh, disjoint seeds. The collector uses the checkpoint's archived SRU and observation wrappers at temperature 1 and records the configured death-shaped reward. It keeps the actual terminal successor and ends the trace there. The following collects two episodes. Use the two resulting files as separate train and validation inputs for a plumbing test.

```sh
run=concept_mapping/runs/v3_trail_30p25b_sleep_actor_100m
python -m token_wm.symbolic_itc.collect \
  --study "$run/control/gru" \
  --checkpoint "$run/src/wandb/run-20261130_064009-ce9834f3/files/policies/30350245888" \
  --first-seed 631802 --episodes 2 --out /tmp/sru30-itc
```

Each NPZ contains one continuous episode or fragment with `T+1` observations and `T` actions, rewards and done flags. Both `obs/act/reward/done` and `observations/actions/rewards/done` are supported. Action t conditions the transition from observation t to t+1. Optional `delta_xy[T,2]` and `new_achievements[T,22]` are transition labels. The 1,364-wide motion trace format provides displacement automatically. An optional head trains only when all training episodes supply its labels. Keep reward definitions consistent across a dataset. The loader reads the selected traces into RAM and samples windows within episode boundaries.

## Rollouts and evaluation

The collector stores observations as `terrain`, `mobs` and `player`. Use `--parallel N` to collect N independent worlds at a time. For multi-GPU training, `--devices N` splits the global batch across N local devices.

To render three held-out episodes side by side, run `python -m token_wm.symbolic_itc.compare --model MODEL --episodes OPENING.npz ACHIEVEMENT.npz HEALTH_LOSS.npz --out OUTPUT_DIR`. The second and third episodes must contain the named event with room for the forecast. The video uses the recorded actions on both sides. After the shared initial context the model feeds its own predictions back in.

Load a checkpoint with `model, params, context = load_model(path)`. Call `imagine(model, params, history, past_actions, actions, key, itc=True)` with observations shaped `[B,C,1345]`, already executed actions `[B,C-1]` and candidate actions `[B,H]`. History ends at the decision state. Use up to the trained context length. Outputs have batch and horizon axes. A predicted termination makes that lane absorbing for the remaining steps. At an actual episode reset, start a new history.

The CLI includes a persistence baseline that repeats the last observation. It compares free-running sampled predictions at horizons 1 and H on the same held-out windows with the same keys. It reports terrain accuracy, exact entity-mask matches among cells occupied in either the prediction or target, and health-loss precision/recall relative to the starting health. Counts accompany each rate. An empty event denominator is reported as null. A short build check verifies plumbing. Estimating decision quality requires enough real damage events and an evaluation of alternative actions in independent simulator forks.
