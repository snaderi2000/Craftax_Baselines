"""Evaluate a single EPO master and its frozen trail parent on the same fresh worlds."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

from experiments.trajectory_concepts_ppo import FrozenTrail, select, stream_keys, world_panel, write_json
from craftax.craftax_classic.constants import Achievement, BlockType
from experiments.gtrxl_ppo import make_env
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np
from symbolic_map_memory import simulator_state


METRICS = ("all_22", "collect_diamond", "eat_plant", "nonlava_death", "lava_death", "timeout", "censored")
FIELDS = ("world_seed", *(f"{who}_{name}" for who in ("parent", "master") for name in (*METRICS, "length")))


def check_inference(trail, policy, env, parent, head, keys, gene_dim, seed, expect_identical):
    """Compare the independent Flax parent to the exported master on identical real histories."""
    @jax.jit
    def check(parent, head, keys):
        obs, state = jax.vmap(env.reset, (0, None))(keys, env.default_params)
        hidden = trail.zero_hidden(len(keys))
        reset = jnp.zeros(len(keys), bool)
        genes = jnp.zeros((len(keys), gene_dim), jnp.float32)
        step = jax.vmap(env.step, (0, 0, 0, None))

        def tick(carry, _):
            obs, state, ref_hidden, master_hidden, ended = carry
            ref_hidden, ref_dist, ref_value = trail.net.apply(parent, ref_hidden, (obs[None], ended[None]))
            master_hidden, features, base_logits, base_value = policy.features(parent, master_hidden, obs, ended)
            logits, value = policy.head(head, features, base_logits, base_value, genes)
            ref_logits = ref_dist.logits[0]
            t = simulator_state(state).timestep
            action_keys = stream_keys(keys, t, 1, seed)
            actions = jax.vmap(jax.random.categorical)(action_keys, ref_logits)
            master_actions = jax.vmap(jax.random.categorical)(action_keys, logits)
            differences = jnp.stack((
                jnp.max(jnp.abs(ref_hidden - master_hidden)),
                jnp.max(jnp.abs(jax.nn.softmax(ref_logits) - jax.nn.softmax(logits))),
                jnp.max(jnp.abs(ref_value[0] - value)),
                jnp.max(actions != master_actions),
            ))
            obs, state, _, done, _ = step(stream_keys(keys, t, 2, seed), state, actions, env.default_params)
            return select(~ended, (obs, state, ref_hidden, master_hidden, done), carry), differences

        _, differences = jax.lax.scan(tick, (obs, state, hidden, hidden, reset), None, length=4)
        return differences.max(axis=0)

    differences = np.asarray(check(parent, head, keys))
    report = dict(zip(("hidden_max_abs", "action_probability_max_abs", "value_max_abs",
                       "any_sampled_action_mismatch"), differences.tolist(), strict=True))
    if not np.isfinite(differences).all():
        raise ValueError(f"Non-finite inference outputs: {report}")
    if expect_identical and (max(differences[:3]) > 1e-4 or differences[3]):
        raise ValueError(f"Initial master differs from the parent on matched histories: {report}")
    return report


def make_rollout(trail, policy, env, seed, step_cap, gene_dim):
    reset = jax.vmap(env.reset, (0, None))
    step = jax.vmap(env.step, (0, 0, 0, None))

    def run(parent, head, keys, use_master):
        obs, state = reset(keys, env.default_params)
        hidden = trail.zero_hidden(len(keys))
        done = jnp.zeros(len(keys), dtype=bool)
        gene = jnp.zeros((len(keys), gene_dim), dtype=jnp.float32)

        def active(frame):
            _, state, _, terminal = frame
            raw = simulator_state(state)
            return ~terminal & ~jnp.all(raw.achievements, axis=-1) & (raw.timestep < step_cap)

        def tick(frame):
            obs, state, hidden, terminal = frame
            if use_master:
                hidden, features, base_logits, base_value = policy.features(parent, hidden, obs, terminal)
                logits, _ = policy.head(head, features, base_logits, base_value, gene)
            else:
                hidden, logits, _ = trail.policy(parent, obs, hidden, terminal)
            time = simulator_state(state).timestep
            action = jax.vmap(jax.random.categorical)(stream_keys(keys, time, 1, seed), logits)
            obs, state, _, ended, _ = step(stream_keys(keys, time, 2, seed), state, action, env.default_params)
            return select(active(frame), (obs, state, hidden, ended), frame)

        frame = (obs, state, hidden, done)
        _, state, _, ended = jax.lax.while_loop(lambda f: active(f).any(), tick, frame)
        raw = simulator_state(state)
        i, j = raw.player_position.T
        lava = raw.map[jnp.arange(len(keys)), i, j] == BlockType.LAVA.value
        victory = raw.achievements.all(axis=-1)
        lost = ~victory & ended
        return jnp.stack((
            victory, raw.achievements[:, Achievement.COLLECT_DIAMOND.value],
            raw.achievements[:, Achievement.EAT_PLANT.value],
            lost & ~lava & (raw.player_health <= 0), lost & lava,
            lost & ~lava & (raw.player_health > 0), ~ended & ~victory, raw.timestep,
        ), axis=-1)

    return jax.jit(run, static_argnames=("use_master",))


def summarize(rows, seed):
    n = len(rows)
    metrics = {}
    counts = {"parent": {}, "master": {}}
    for name in METRICS:
        parent, master = (np.array([int(row[f"{who}_{name}"]) for row in rows])
                          for who in ("parent", "master"))
        counts["parent"][name], counts["master"][name] = int(parent.sum()), int(master.sum())
        diff = master - parent
        worse = int(np.sum(diff == -1))
        better = int(np.sum(diff == 1))
        # Each paired world contributes -1, 0 or +1. Multinomial resampling
        # of these frequencies gives the paired-world bootstrap without a large index matrix.
        frequencies = np.asarray([worse, n - worse - better, better]) / n
        samples = np.random.default_rng(seed).multinomial(n, frequencies, size=10000)
        ci = 100 * np.quantile((samples[:, 2] - samples[:, 0]) / n, [.025, .975])
        metrics[name] = dict(difference_pp=float(100 * diff.mean()), ci95_pp=ci.tolist(),
                             master_only=better, parent_only=worse)
    for who, values in counts.items():
        if sum(values[k] for k in ("all_22", "nonlava_death", "lava_death", "timeout", "censored")) != n:
            raise ValueError(f"Outcomes do not account for all worlds for {who}")
        values["all_22_pct"] = 100 * values["all_22"] / n
    return counts, metrics


def evaluate(args):
    from train_trail_epo import EpoPolicy, settings

    if min(args.worlds, args.batch_size, args.max_steps) <= 0 or not 0 <= args.seed < 2**32:
        raise ValueError("Need positive counts and a uint32 evaluation seed")
    preset = json.loads(args.config.read_text())
    cfg = settings(preset)
    trail = FrozenTrail(preset["parent_config"])
    checkpoint_bytes = args.checkpoint.read_bytes()
    parent_checkpoint = Path(preset["parent_checkpoint"]).resolve()
    panel = world_panel(dict(eval_seed=args.seed, eval_worlds=args.worlds, world_seeds_file=None))
    identity = dict(
        parent_checkpoint=str(parent_checkpoint), master_checkpoint=str(args.checkpoint.resolve()),
        master_sha256=hashlib.sha256(checkpoint_bytes).hexdigest(),
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        parent_config_sha256=hashlib.sha256(Path(preset["parent_config"]).read_bytes()).hexdigest(),
        evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        seed=args.seed, worlds=len(panel), temperature=1.0, attempts_per_world=1,
        max_steps=args.max_steps, stop_at_all_22=True, expect_identical=args.expect_identical,
        panel_sha256=hashlib.sha256(panel.astype("<u4").tobytes()).hexdigest(),
    )
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "evaluation_config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError(f"Different checkpoint or panel already registered at {out}")
    write_json(manifest, identity)
    rows = []
    episodes_file = out / "episodes.csv"
    if episodes_file.exists():
        with episodes_file.open(newline="") as f:
            rows = list(csv.DictReader(f))
        if [int(row["world_seed"]) for row in rows] != panel[:len(rows)].tolist():
            raise ValueError(f"Saved episode rows do not match the evaluation panel at {out}")
    if len(rows) < len(panel):
        parent = trail.load(parent_checkpoint)
        policy = EpoPolicy(trail, cfg)
        params = serialization.from_bytes(policy.init(jax.random.PRNGKey(0)), checkpoint_bytes)
        env = make_env(trail.config)
        keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(panel[:min(2, len(panel))]))
        inference = check_inference(trail, policy, env, parent, params, keys, cfg["gene_dim"],
                                    args.seed, args.expect_identical)
        write_json(out / "inference_check.json", inference)
        rollout = make_rollout(trail, policy, env, args.seed, args.max_steps, cfg["gene_dim"])
        for start in range(len(rows), len(panel), args.batch_size):
            seeds = panel[start:start + args.batch_size]
            keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(np.resize(seeds, args.batch_size)))
            members = [np.asarray(rollout(parent, params, keys, use_master=enabled)) for enabled in (False, True)]
            if args.expect_identical and not np.array_equal(members[0], members[1]):
                raise ValueError("Initial master and parent differ in matched episode records")
            for i, seed in enumerate(seeds):
                values = [int(seed), *members[0][i].tolist(), *members[1][i].tolist()]
                rows.append(dict(zip(FIELDS, values, strict=True)))
            tmp = episodes_file.with_suffix(".tmp")
            with tmp.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(episodes_file)
            write_json(out / "progress.json", dict(completed_pairs=len(rows), total_pairs=len(panel)))
    counts, paired = summarize(rows, seed=args.seed)
    summary = {**identity, "policies": counts, "paired": paired}
    write_json(out / "summary.json", summary)
    print(json.dumps(dict(worlds=len(rows), parent=counts["parent"], master=counts["master"],
                          paired_all_22=paired["all_22"])), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--worlds", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--expect-identical", action="store_true",
                        help="verify that an exported step-zero master reproduces its frozen parent")
    evaluate(parser.parse_args())
