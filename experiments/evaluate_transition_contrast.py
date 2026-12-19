"""Evaluate frozen transition heads on shared, held-out Craftax Classic trajectories."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from craftax.craftax_classic.constants import Action
from craftax.craftax_env import make_craftax_env_from_name
from evaluate_reward_shaped_ppo import jax, jnp
from flax.traverse_util import unflatten_dict
from models.actor_critic import ActorCritic
import orbax.checkpoint as ocp
import transition_contrast as contrast


def load_params(checkpoint, require_head):
    payload = checkpoint / "default" if (checkpoint / "default").is_dir() else checkpoint
    if not (payload / "_METADATA").is_file():
        raise FileNotFoundError(f"Missing Orbax checkpoint metadata at {payload}")
    reader = ocp.PyTreeCheckpointer()
    path = str(payload.resolve())
    # Orbax's metadata() resolves saved CUDA shardings even on CPU. Read only
    # the parameter key paths, then ask Orbax for those arrays on the host.
    records = json.loads((payload / "_METADATA").read_text())["tree_metadata"].values()
    keys = [tuple(k["key"] for k in rec["key_metadata"]) for rec in records]
    template = unflatten_dict({k: 0 for k in keys if k[0] == "params"})
    restore_args = jax.tree_util.tree_map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), template)
    params = jax.device_put(reader.restore(path, item=template, transforms={}, restore_args=restore_args)["params"])
    layers = params["params"]
    if layers["Dense_0"]["kernel"].shape[0] != 1345 or layers["Dense_3"]["bias"].size != len(Action):
        raise ValueError(f"{payload} is not a Classic symbolic MLP checkpoint")
    if require_head and "TransitionContrast" not in layers:
        raise ValueError(f"{payload} has no trained TransitionContrast head")
    return params


def study_checkpoint(study, arm, seed, step):
    run = study / f"{arm}_seed{seed}" / "mlp" / "run_manifest.json"
    manifest = json.loads(run.read_text())
    return Path(manifest["local_run"]) / "files" / "policies" / str(step)


def build_collector(params, worlds, seed, block_steps):
    """Each lane plays one world. Exclude its terminal transition and all later rows."""
    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
    net = ActorCritic(len(Action), params["params"]["Dense_0"]["bias"].size)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(jnp.arange(worlds))
    split = jax.vmap(jax.random.split)(keys)
    obs, state = jax.jit(jax.vmap(env.reset, in_axes=(0, None)))(split[:, 0], env.default_params)
    initial = obs, state, split[:, 1], jnp.zeros(worlds, dtype=bool)

    @jax.jit
    def collect(policy_params, carry):
        def step(c, _):
            obs, state, keys, finished = c
            split = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            policy, _ = net.apply(policy_params, obs)
            action = jax.vmap(jax.random.categorical)(split[:, 1], policy.logits)
            next_obs, next_state, _, terminal, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
                split[:, 2], state, action, env.default_params)
            excluded = finished | terminal
            return (next_obs, next_state, split[:, 0], excluded), (next_obs, action, excluded)

        new_carry, (next_obs, actions, excluded) = jax.lax.scan(step, carry, None, length=block_steps)
        obs = jnp.concatenate((carry[0][None], next_obs[:-1]), axis=0)
        return new_carry, (obs, next_obs, actions, excluded)

    return collect, initial


@jax.jit
def score(params, batch):
    margins = jnp.stack(contrast.margins(params, batch))
    return (0.5 + 0.5 * jnp.sign(margins)).mean(axis=0), jax.nn.softplus(-margins).mean(axis=0)


def accumulate(totals, actions, valid, scores):
    for i, metric in enumerate(scores):
        totals[:, i] += np.bincount(actions[valid], weights=np.asarray(metric)[valid], minlength=len(Action))


def summary(count, correct, shuffled):
    pairs = int(np.sum(count))
    if not pairs:
        return {"valid_pair_draws": 0}
    true_acc, true_loss = np.sum(np.reshape(correct, (-1, 2)), axis=0) / pairs
    shuffle_acc, shuffle_loss = np.sum(np.reshape(shuffled, (-1, 2)), axis=0) / pairs
    return dict(valid_pair_draws=pairs, comparisons=2 * pairs, true_action_accuracy=true_acc,
                shuffled_action_accuracy=shuffle_acc, accuracy_difference_pp=100 * (true_acc - shuffle_acc),
                true_action_loss=true_loss, shuffled_action_loss=shuffle_loss)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=ROOT / "concept_mapping/runs/transition_contrast_100m")
    p.add_argument("--step", type=int, default=100007936, help="Exact saved environment-step count")
    p.add_argument("--control-seed", type=int, default=101)
    p.add_argument("--seeds", type=int, nargs="+", default=[101, 102, 103, 104], help="Treatment training seeds")
    p.add_argument("--control-checkpoint", type=Path, help="Override control checkpoint discovery")
    p.add_argument("--treatment-checkpoints", type=Path, nargs="+", help="Explicit checkpoints in --seeds order")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--panel-seed", type=int, default=901073)
    p.add_argument("--worlds", type=int, default=32)
    p.add_argument("--steps-per-world", type=int, default=512)
    p.add_argument("--block-steps", type=int, default=64)
    p.add_argument("--pair-draws-per-block", type=int, default=512)
    args = p.parse_args()
    if (args.worlds < 1 or args.block_steps < 2 or args.steps_per_world < args.block_steps
            or args.steps_per_world % args.block_steps or args.pair_draws_per_block < 1):
        p.error("Use positive sizes, a block of at least two steps, and a whole number of blocks")
    if len(set(args.seeds)) != len(args.seeds):
        p.error("Treatment seeds must be unique")
    if args.treatment_checkpoints and len(args.treatment_checkpoints) != len(args.seeds):
        p.error("Supply one --treatment-checkpoints path for each --seeds value")
    control_path = args.control_checkpoint or study_checkpoint(args.study, "control", args.control_seed, args.step)
    paths = (dict(zip(args.seeds, args.treatment_checkpoints)) if args.treatment_checkpoints else
             {seed: study_checkpoint(args.study, "contrast", seed, args.step) for seed in args.seeds})
    control = load_params(control_path, False)
    treatments = {seed: load_params(path, True) for seed, path in paths.items()}
    collect, carry = build_collector(control, args.worlds, args.panel_seed, args.block_steps)
    draw_pairs = jax.jit(contrast.make_batch, static_argnums=5)
    pair_key = jax.random.fold_in(jax.random.PRNGKey(args.panel_seed), 0xDEC0DE)
    shuffle_rng = np.random.default_rng([args.panel_seed, 0xAB1A7E])
    eligible_steps = np.zeros(args.worlds, dtype=int)
    count = np.zeros(len(Action), dtype=int)
    by_seed = {seed: np.zeros((2, len(Action), 2)) for seed in args.seeds}
    changed = 0
    blocks = args.steps_per_world // args.block_steps
    for block in range(blocks):
        carry, (obs, next_obs, actions, excluded) = collect(control, carry)
        eligible_steps += (~np.asarray(excluded)).sum(axis=0)
        batch = draw_pairs(obs, next_obs, actions, excluded, jax.random.fold_in(pair_key, block),
                           args.pair_draws_per_block)
        valid = np.asarray(batch.valid, dtype=bool)
        action = np.asarray(batch.action)
        count += np.bincount(action[valid], minlength=len(Action))
        shuffled = action.copy()
        shuffled[valid] = shuffle_rng.permutation(action[valid])
        changed += int(np.sum(shuffled[valid] != action[valid]))
        ablated = batch._replace(action=jnp.asarray(shuffled))
        for seed, params in treatments.items():
            accumulate(by_seed[seed][0], action, valid, score(params, batch))
            accumulate(by_seed[seed][1], action, valid, score(params, ablated))

    if not count.sum():
        raise RuntimeError("The held-out panel produced zero valid pair draws")
    results = {}
    for seed, (correct, ablated) in by_seed.items():
        results[seed] = dict(checkpoint=str(paths[seed].resolve()), **summary(count, correct, ablated),
                             by_executed_action={a.name: summary(count[a.value], correct[a.value], ablated[a.value])
                                                 for a in Action})
    report = dict(behavior_checkpoint=str(control_path.resolve()), control_seed=args.control_seed, checkpoint_step=args.step,
                  environment="Craftax-Classic-Symbolic-v1", policy_temperature=1, panel_seed=args.panel_seed,
                  worlds=args.worlds, steps_per_world=args.steps_per_world, block_steps=args.block_steps,
                  nonterminal_transitions=int(eligible_steps.sum()), nonterminal_steps_by_world=eligible_steps.tolist(),
                  attempted_pair_draws=blocks * args.pair_draws_per_block, valid_pair_draws=int(count.sum()),
                  shuffled_action_actually_changed=changed, chance_accuracy=0.5,
                  methodology=("The frozen control supplies all observations and executed actions. Within each block "
                               "the training sampler draws nearby same-world, same-action transitions with replacement. "
                               "Terminal rows, later rows and identical candidate effects are excluded. Each valid pair "
                               "contributes two real-versus-swapped comparisons, with half credit for ties. To test "
                               "action sensitivity, permute valid executed actions within each block, preserving "
                               "their frequencies and holding states, candidate effects and pairs fixed. Per-action "
                               "breakdowns use the original action. Pair draws from one world can overlap."),
                  treatments=results)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp.json")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(args.out)
    print(f"{count.sum()} valid pair draws on {args.worlds} worlds. Wrote {args.out}", flush=True)
    for seed, result in results.items():
        print(f"seed {seed}: true {result['true_action_accuracy']:.2%}, "
              f"shuffled {result['shuffled_action_accuracy']:.2%}", flush=True)


if __name__ == "__main__":
    main()
