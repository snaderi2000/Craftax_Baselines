# Efficient concept learning in Craftax Classic

**Prepared on Darnassus, December 12, 2026.** This study is manual. Installing these files starts no worker, reserves no GPU and adds no jobs to the existing queues. The full development comparison and the 200M trials have yet to run.

The [Field Atlas theory note](https://craftax-gru-field-atlas.active-bard-9913.chatgpt.site/concepts.html) describes how one discovery could suggest a reusable relationship. The first implementation asks whether reserving rare experience and learning from its history improve forecasts and decisions on fresh worlds. Code labels are learned from native inputs. Achievement names and simulator state play no role in selecting what to replay.

## Run after the existing work finishes

Use the Darnassus checkout and its existing environment. Run one command at a time. Each command stays in the foreground, so use an interactive session that can stay open for the duration. Set GPU to an idle card from 2 through 7. Run directories must be fresh. Do not put output inside the source snapshot.

```bash
cd ~/Craftax_Baselines/experiments/episodic_replay_20261212
PY="$HOME/miniconda3/envs/jax-v100-cuda12/bin/python"
ROOT="$HOME/Craftax_Baselines/concept_mapping/runs/episodic_replay_200m_20261212"
GPU=2
"$PY" study.py --help
```

### 1. Record once, then compare on the same experience

```bash
"$PY" study.py --root "$ROOT" --gpu "$GPU" --stage record --arm raw
"$PY" study.py --root "$ROOT" --gpu "$GPU" --stage offline --arm raw
"$PY" study.py --root "$ROOT" --gpu "$GPU" --stage offline --arm raw --no-reward-trigger
```

The recording is a separate 256-rollout raw-surprise development run with training seed 190. At rollout 32 it saves the current GRU, transformer, optimizer states and frozen event detector. It stores the next 224 ordered shards with their exact four-frame histories. Each shard has 64 steps and lanes 0–39. Lanes 0–3 supply progress probes, 4–7 supply held-out forecasts and 8–39 supply the offline fitting data. The online trainer uses 8–255 for replay. Ordinary PPO learns from all lanes on fresh rollouts. The holdout is for replay and auxiliary diagnostics. The official evaluation worlds remain separate. The stream may start or end partway through an episode.

The offline stage restores the same checkpoint separately for each arm. It generates no worlds and takes no PPO steps. It uses 896 transformer fits per arm, with 128 examples per fit. Every sequence arm uses the same head shape and a maximum of 64 prefixes of 32 observations per update. Compare the actual counts and runtime, including compilation, before drawing conclusions. The negative-trigger ablation disables the detector's reward onset signal only. Ordinary training rewards and the controller remain unchanged.

Inspect `$ROOT/offline/seed-190/raw/results.json` and `fewshot.json`. The other variant is in `raw-no-reward`. Look for lower held-out world loss for protected versus raw. Compare chain with window, shuffle and contrast using forecast bits and Brier score at each horizon. Lower is better. Check that the observation counts are adequate, that shuffling actually changed links, and that the contrast arm found matches. If the controls have little support, treat the comparison as inconclusive. A win against corrupted targets alone does not establish a benefit. Use [FEWSHOT.md](FEWSHOT.md) to interpret the 1, 2, 4 and 8 episode readout experiment.

### 2. Smoke each selected method

```bash
ARM=chain
"$PY" study.py --root "$ROOT" --gpu "$GPU" --stage smoke --arm "$ARM"
```

Smoke runs use full-sized training batches, seed 190, a two-rollout detector warmup, 12 updates and four frozen evaluation episodes. They reload a saved policy and check the completed history, planner, probe counts and evaluation metadata. Smoke runs exercise the pipeline. They cannot establish the effect of long-delay practice. For the ablation add `--no-reward-trigger` to both smoke and train.

### 3. Launch individual 200M runs only after reviewing the offline results

```bash
SEED=191
"$PY" study.py --root "$ROOT" --gpu "$GPU" --stage train --arm "$ARM" --seed "$SEED" --offline-reviewed
```

The review flag records a human decision. The program checks for a verified offline comparison with matching code and trigger, and a verified smoke test for that method. It does not decide whether the science merits spending the budget. If the offline data do not support linked histories, revisit the representation before running the matrix. The primary plan fixes chain as the sequence method. Both probe arms build on chain. Substituting another objective calls for a matched change to both probe arms and new smoke tests.

| Arm | Change relative to the common baseline | Role |
| --- | --- | --- |
| raw | 96 uniform rows, 32 highest-surprise rows from 256 candidates | Reference |
| protected | Reserve the single rare transition in each scheduled clip | Admission only |
| window | Up to eight contiguous transitions with a contiguous prefix | Temporal control |
| chain | Up to eight transitions across gaps and earlier event frames in each prefix | Long history |
| shuffle | Same chain rows, permute future labels within matching context and validity masks | Link control |
| contrast | Attempt matched negative replacements for about half the eligible auxiliary examples | Near misses |
| random | Chain with uniform exploratory actions | Exploration control |
| disagreement | Chain with committee-selected exploratory actions | Active learning |

The primary online matrix uses raw, protected, chain, random and disagreement at seeds 191, 192 and 193. The other three arms are offline controls that can also be run online. Fifteen main runs imply 2,999,992,320 real training steps, excluding development, smoke and evaluation. The three paired evaluation seeds are 2026121221, 2026121222 and 2026121223. Each frozen evaluation runs 1,024 worlds at temperature 1 with a 10,000-step episode cap and probes off. The primary endpoint is winning all 22 achievements in a single episode.

```bash
"$PY" report_episodic.py --root "$ROOT"
```

After all 15 runs finish, this prints per-seed counts, paired gains and losses, elapsed training time and mean percentage-point differences. It rejects missing results, mixed code, mismatched settings and incomplete world IDs. Report each seed. The 1,024 worlds within a seed share one trained agent.

## What changes during learning

- **Common protocol.** The shared `experiments/ppo_presets/native_surprise_200m.json` specifies native 1,345 inputs, a 256-unit GRU, 256 environments, 64 steps per rollout, four PPO epochs and eight minibatches. 12,207 complete updates give 199,999,488 real steps. Keep the −2 death penalty, ordinary task rewards, no added trail or displacement inputs, and no extra lava penalty. The transformer takes four recent observations and a queried action. Search uses its one-step forecast and the policy's value estimate. World generation occurs on demand. See [RESETS.md](RESETS.md) for the inherited reset implementation.
- **Event discovery.** After 32 normal rollouts, freeze learned input projections of the transformer. Fit 64 context prototypes and 64 normalized change prototypes using the last warmup block's training lanes. An action-conditioned residual boosts unusually large changes. The detector also proposes rare reward onsets and approximately one random boundary per 256 transitions. All proposals get a learned change code. Independent online checkpoints can assign different meanings to the same integer. Compare codes directly only under a shared frozen encoder.
- **Reservation.** A 2,048-step ring retains each eligible lane separately. The first occurrence of a family in a recorded episode is eligible. Give priority to as-yet unreserved families, then capped salience divided by the square root of one plus episode frequency. Admit at most four per rollout and one per family. Copy clips out before overwrite. Each admission schedules uses at lags 0, 4, 16 and 64 rollouts. The maximum is 16 clips per rollout. The remaining targeted slots go to surprise replay. Exclude collisions with the live draw for that fit. Reservations still outstanding when the budget ends are reported and never cause extra steps.
- **Link discovery.** For the chain arm, count earlier event families once per admitted endpoint and use their repeated co-occurrence to prioritize predecessors. Add geometric lookbacks and fill short gaps chronologically. Evidence of an association does not identify a cause. Past event frames in the prefix show the observation after that change. The prefix ends at the decision frame and uses no later observation. For long prefixes up to eight frames come from earlier event times, followed by recent history. The network sees observations only. It receives no elapsed-time labels or event IDs as input.
- **Practice.** Predict which of 64 codes occur within 16, 64, 256 and 1,024 actions. Use only fully observed horizons or known episode endings. Reset at the first real observation after left padding. A balanced binary loss trains a separate linear head with Adam at 0.001 and one clipped shared-feature SGD step of at most 0.001 in norm. PPO moments and step count stay unchanged by that loss. Never replay old policy actions as fresh PPO samples. Frozen scoring uses ordinary contiguous prefixes. Balanced learning can distort calibration, so inspect both forecast scores.
- **Controls.** Shuffle requires matching context and horizon mask. Singleton groups stay intact. Contrast needs another lane at the same time, the same pre-action context, the whole follow-up in one episode and no target event in the interval. If none qualifies, retain the positive. This is an observational comparison. Other causes can still differ.
- **Probing.** Four predictors estimate changes to random projection bits, reward signs and termination conditional on context and action. Their disagreement is the entropy of their mean forecast minus mean individual entropy. The random arm uses the same scheduled slots. There are 124 probes per 16,384 real interactions, about 0.76%. These decisions count in the real budget. The behavior distribution is recorded. The actor and entropy losses omit forced samples. The critic and returns include what actually happened. No simulator branches or hidden-state interventions are used.

## Diagnostics and recovery

Each stage writes `ROOT/stage/seed-N/arm` plus sibling log and status files. A verified status means completion checks passed. Inspect `recipe.json`, `history.jsonl`, `memory-STEPS.json`, policy, world and auxiliary checkpoints, and `final_eval/episodes.csv`. History records admissions, unreserved first occurrences, pending reservations, selected rows, long gaps, changed links, near misses, probe counts and auxiliary updates. Memory snapshots report first ticks relative to capture start, distinct episodes, admitted events, scheduled uses and ordered pair counts. Scheduled uses count reserved clips only. Repeated training draws do not become new observations.

The launcher waits for no resources. It exits if either predecessor lacks terminal records, the requested GPU is locked or uses at least 100 MiB, or output already exists. It takes the same device lock as the earlier studies, pins one device, requires the original Python environment and checks at least 10 GiB free. It never edits predecessor files. A failed run retains its evidence. Preserve that output and use a fresh root for a new comparison. Snapshots support evaluation, not exact training resumption with replay memory.

For CPU checks run `bash validate_cpu.sh`. This sets the JAX backend to CPU, tests the components and existing regressions, traces full training dimensions, runs a tiny PPO stream and evaluates six offline methods. The small stream is a wiring check. Its two eligible comparison updates cannot support a learning claim. No production GPU smoke, development recording or 200M run is included in this validation.

This implementation tests the value of preserving and predicting event histories. Object binding, full multi-event program induction, a goal-conditioned return policy, pixel encoders and search over whole concepts are future extensions. They are described separately from the tested symbolic code.
