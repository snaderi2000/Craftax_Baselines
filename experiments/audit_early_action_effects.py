"""Audit the two effect branches on identical histories from the frozen control."""

import argparse
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from craftax.craftax_env import make_craftax_env_from_name

from evaluate_reward_shaped_ppo import load_frozen_params, select_policy_actions
from models.scratch_action_effects import EFFECT_NAMES, decode_rules, effect_targets
from symbolic_motion_inputs import with_motion_inputs


def load_arm(directory, name):
    cfg = json.loads((directory / "inference_config.json").read_text())
    cfg = {key.upper(): value for key, value in cfg.items()}
    if cfg.get("ACTION_EFFECT_MODE", "control") != name or not cfg.get("MOTION_INPUTS") or cfg.get("MASK_ACTION_EFFECTS"):
        raise ValueError(f"{directory}: expected {name} and ordinary motion inputs")
    final_eval = directory / "evaluation_wallclock" / "summary.json"
    if final_eval.is_file():
        summary = json.loads(final_eval.read_text())
    else:
        progress = json.loads((directory / "progress.json").read_text())
        if progress.get("training_exit_code") != 0 or not progress.get("final_checkpoint"):
            raise ValueError(f"{directory}: final training checkpoint is pending")
        summary = dict(checkpoint=progress["final_checkpoint"], training_steps=progress["actual_training_steps"])
    checkpoint = Path(summary["checkpoint"]).resolve()
    params = load_frozen_params(checkpoint)
    return cfg, params, summary


def control_trajectories(cfg, seed, steps):
    env = with_motion_inputs(make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", False), cfg)
    policy = ActorCriticRNN(17, cfg)
    reset = jax.vmap(env.reset, in_axes=(0, None))
    advance = jax.vmap(env.step, in_axes=(0, 0, 0, None))

    @jax.jit
    def run(params, ids):
        keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(ids)
        starts = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
        obs, state = reset(starts[:, 0], env.default_params)
        hidden = initialize_recurrent_carry(ids.shape[0], cfg)

        def step(carry, _):
            obs, state, keys, hidden, finished = carry
            split = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            hidden, pi, _ = policy.apply(params, hidden, (obs[None], finished[None]))
            action = select_policy_actions(pi.logits[0], split[:, 1])
            new_obs, state, _, done, _ = advance(split[:, 2], state, action, env.default_params)
            targets = effect_targets(obs, new_obs, action, done)
            return ((new_obs, state, split[:, 0], hidden, finished | done),
                    (obs, finished, action, ~finished & ~done, targets))

        _, records = jax.lax.scan(step, (obs, state, starts[:, 1], hidden,
                                        jnp.zeros(ids.shape, bool)), None, length=steps)
        return records

    return run


def read_effects(cfg):
    policy = ActorCriticRNN(17, cfg)
    masked = ActorCriticRNN(17, dict(cfg, MASK_ACTION_EFFECTS=True))

    @jax.jit
    def read(params, obs, finished, action):
        hidden = initialize_recurrent_carry(action.shape[1], cfg)
        outputs, traces = policy.apply(
            params, hidden, (obs, finished), return_effects=True,
            capture_intermediates=lambda layer, method: layer.name == "predicates" and method == "__call__",
            mutable=["intermediates"],
        )
        _, pi, _, effects = outputs
        bit_logits = traces["intermediates"]["action_effects"]["predicates"]["__call__"][0]
        bits = bit_logits > 0
        _, masked_pi, _ = masked.apply(params, hidden, (obs, finished))
        head = params["params"]["action_effects"]
        # Isolate changes due to state-dependent clauses or neural features,
        # preserving the learned constant contribution for each action.
        bias_only = jax.nn.softmax(masked_pi.logits + head["effect_bias"] @ head["effect_utility"], axis=-1)
        full = jax.nn.softmax(pi.logits, axis=-1)
        def difference(reference):
            return (jnp.argmax(full, -1) != jnp.argmax(reference, -1),
                    .5 * jnp.abs(full - reference).sum(axis=-1))
        factual = jnp.take_along_axis(effects, action[..., None, None], axis=-2)[..., 0, :]
        relative_logits = pi.logits - masked_pi.logits
        relative_logits -= relative_logits.mean(axis=-1, keepdims=True)
        if cfg["ACTION_EFFECT_MODE"] == "rules":
            literals = jnp.concatenate([bits, ~bits, jnp.ones_like(bits[..., :1])], axis=-1)
            clauses = jnp.take(literals, head["literal_logits"].argmax(-1), axis=-1).all(axis=-1)
        else:
            clauses = bits[..., :0]
        return (*difference(jax.nn.softmax(masked_pi.logits, axis=-1)), *difference(bias_only),
                factual, relative_logits, bits, clauses)

    return read


def average_precision(labels, predictions):
    """Average precision with tied predictions included at the same threshold."""
    positives = labels.sum()
    if not positives:
        return None
    order = np.argsort(-predictions, kind="stable")
    sorted_scores = predictions[order]
    ends = np.r_[np.where(sorted_scores[:-1] != sorted_scores[1:])[0], len(labels)-1]
    hits = np.cumsum(labels[order])[ends]
    return float(np.sum(np.diff(hits, prepend=0) * (hits / (ends+1))) / positives)


def prediction_metrics(logits, targets, actions, ids):
    # Positive examples carry 8x loss weight in training. Correct that odds
    # shift before measuring squared error. Ranking uses the raw logits.
    probabilities = np.exp(-np.logaddexp(0., -(logits - np.log(8.))))
    action_baseline = np.empty_like(probabilities)
    for fold in (0, 1):
        train = ids % 2 != fold
        test = ~train
        action_count = np.bincount(actions[train], minlength=17)
        hits = np.zeros((17, len(EFFECT_NAMES)))
        np.add.at(hits, actions[train], targets[train])
        # One pseudo-observation at the training-fold global prevalence gives
        # finite predictions even for an action unobserved in that fold.
        prevalence = (targets[train].sum(axis=0) + .5) / (train.sum()+1.)
        action_rates = (hits + prevalence) / (action_count[:, None] + 1.)
        action_baseline[test] = action_rates[actions[test]]
    metrics = {}
    for j, name in enumerate(EFFECT_NAMES):
        observed = targets[:, j]
        metrics[name] = dict(
            positives=int(observed.sum()), prevalence=float(observed.mean()),
            average_precision=average_precision(observed, logits[:, j]),
            action_only_average_precision=average_precision(observed, action_baseline[:, j]),
            brier=float(np.mean((probabilities[:, j] - observed)**2)),
            action_only_brier=float(np.mean((action_baseline[:, j] - observed)**2)),
        )
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("control", "neural", "rules"):
        parser.add_argument(f"--{name}", type=Path, required=True, help="Arm directory containing inference_config.json")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON")
    parser.add_argument("--seed", type=int, default=29112689)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--steps", type=int, default=512)
    args = parser.parse_args()
    if args.worlds < 2 or args.batch < 1 or not 1 <= args.steps <= 10000:
        parser.error("Require at least two worlds, a positive batch, and 1 to 10000 steps")
    arms = {name: load_arm(getattr(args, name), name) for name in ("control", "neural", "rules")}
    if len({info["training_steps"] for _, _, info in arms.values()}) != 1:
        raise ValueError("Training checkpoints have different budgets")
    collect = control_trajectories(arms["control"][0], args.seed, args.steps)
    readers = {name: read_effects(arms[name][0]) for name in ("neural", "rules")}
    observations = {name: [] for name in readers}
    logits = {name: [] for name in readers}
    relative, bits, clauses = ({name: [] for name in readers} for _ in range(3))
    targets, actions, ids = [], [], []
    for start in range(0, args.worlds, args.batch):
        world_ids = np.arange(start, start+args.batch)
        obs, finished, action, valid, target = collect(arms["control"][1], world_ids)
        active = ~np.asarray(finished) & (world_ids < args.worlds)
        feasible = np.asarray(valid) & (world_ids < args.worlds)
        targets.append(np.asarray(target)[feasible])
        actions.append(np.asarray(action)[feasible])
        ids.append(np.broadcast_to(world_ids, action.shape)[feasible])
        for name, read in readers.items():
            changed, tv, feature_changed, feature_tv, factual, delta, bit, clause = jax.device_get(
                read(arms[name][1], obs, finished, action))
            observations[name].append(np.stack([changed[active], tv[active], feature_changed[active], feature_tv[active]], axis=1))
            logits[name].append(factual[feasible])
            relative[name].append(delta[active])
            bits[name].append(bit[active])
            clauses[name].append(clause[active])
    targets, actions, ids = map(np.concatenate, (targets, actions, ids))
    result = dict(seed=args.seed, worlds=args.worlds, max_steps=args.steps, temperature=1.,
                  behavior="Frozen control, common observation/action histories for both branches",
                  aux_comparator="Action-only outcome frequencies estimated on the opposite even/odd world fold",
                  checkpoints={name: info["checkpoint"] for name, (_, _, info) in arms.items()}, arms={})
    for name in readers:
        decisions = np.concatenate(observations[name])
        changed, tv, feature_changed, feature_tv = decisions.mean(axis=0, dtype=float)
        result["arms"][name] = dict(
            decisions=len(decisions), nonterminal_transitions=len(ids),
            branch_mask_argmax_change_pct=100*changed, branch_mask_mean_tv=tv,
            keep_bias_only_argmax_change_pct=100*feature_changed, keep_bias_only_mean_tv=feature_tv,
            state_varying_relative_logit_rms=float(np.sqrt(np.concatenate(relative[name]).var(axis=0, dtype=float).mean())),
            bit_active_fraction=np.concatenate(bits[name]).mean(axis=0).tolist(),
            clause_active_fraction=np.concatenate(clauses[name]).mean(axis=0).tolist(),
            effects=prediction_metrics(np.concatenate(logits[name]), targets, actions, ids),
        )
        if name == "rules":
            decoded = decode_rules(arms[name][1]["params"]["action_effects"])
            for rule, frequency in zip(decoded, result["arms"][name]["clause_active_fraction"]):
                rule["active_fraction"] = frequency
            result["arms"][name]["rules"] = decoded
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
