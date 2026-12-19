# Can a frozen GRU predict events from a few examples?

From the source directory, run

```sh
python -m experiments.fewshot --data trajectory_features --out scores.json
python -m unittest test_fewshot
```

Use development worlds separate from the final benchmark. Store disjoint
episodes in `train.npz` and `test.npz`. Each observed target lies exactly 16
real steps after its prefix in the same episode. Include non-events and omit
censored targets. Freeze the same GRU and event codebook for both splits.

| Field | Meaning |
| --- | --- |
| `x`, `short` | Two [N,256] GRU embeddings ending at the same frame, using the full prefix and its final four frames respectively |
| `event` | [N] integer family 0–63 or −1 for no proposal |
| `episode` | [N] integer episode ID unique across lanes and splits |
| `context` | [N] integer context ID from a shared training-only codebook, used only for transfer scoring |

For each family, draw one positive row per distinct successful training
episode. Use nested sets of 1, 2, 4 and 8 positives. Each draw also uses
one row from each of eight distinct training episodes without that family.
Reuse the same negatives at every count and the same support for both
embeddings. Exclude every other training row from fitting. Each probe starts
at zero and takes 32 full-batch logistic gradient steps of size 1 on
unit-normalized embeddings plus an intercept. Each class has half the weight.
The default averages eight draws with seed 0. Controls are `--negatives`,
`--steps`, `--repeats` and `--seed`.

Use `macro.all.<shots>.matched` for the learning curve. This averages families
eligible at all four counts. `available` includes rarer families when possible.
The `families` section lists counts, missing support and per-family results.
`transfer` considers test contexts observed in training but never paired
with this event there. Scoring requires both classes. Positive
`x_minus_short` favors the longer prefix for AUROC and average precision
(`ap`). Negative differences favor it for Brier score. Balanced fitting can
affect calibration.

These are per-row predictive scores. Repeated observations and support draws
can share episodes. The shot limit applies to the fresh probe. Prior GRU or
codebook training may already encode the concept. To claim first discovery,
verify checkpoint provenance and episode completeness separately. Evaluate
behavior in a separate online experiment.

In the integrated offline comparison, the sampler takes one anchor per
16 actions per eligible lane and asks about the transition on the sixteenth
action, dropping windows that cross a reset. It compares a 32-frame prefix
against its final four frames and uses the development seed. The additional
`episode_events` uint64 field flags families observed anywhere in the
recorded part of each episode. This prevents a positive between sampled
anchors from entering the negative support. A family can be present without
having an eligible positive anchor. Transfer here means an unseen pairing
in the sampled training panel.
