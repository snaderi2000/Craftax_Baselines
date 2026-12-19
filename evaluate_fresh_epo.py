"""Paired one-attempt evaluation of fresh PPO and the EPO leader."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Achievement, BlockType
from flax import serialization

from run_reward_shaped_architectures import write_json


ACHIEVEMENTS = tuple(a.name.lower() for a in sorted(Achievement, key=lambda a: a.value))
OUTCOMES = ("all_22", "nonlava_death", "lava_death", "timeout", "censored")
METRICS = (*OUTCOMES, "n_achievements", "length", "original_return", *ACHIEVEMENTS)


def world_panel(seed, worlds):
    if not 0 <= seed < 2**32 or worlds < 1:
        raise ValueError("Choose a uint32 evaluation seed and a positive world count")
    panel = np.random.default_rng(seed).integers(0, 2**32, size=worlds, dtype=np.uint32)
    if len(np.unique(panel)) != len(panel):
        raise ValueError("Evaluation panel contains a duplicate world")
    return panel


def evaluation_policy(preset):
    from train_fresh_epo import fresh_policy, fresh_settings, make_environment

    cfg = fresh_settings(preset)
    env = make_environment(cfg, shaped=False)
    return env, fresh_policy(cfg)


def load_checkpoint(path, arm, steps):
    path = Path(path)
    payload = path.read_bytes()
    metadata = json.loads(path.with_suffix(".json").read_text())
    digest = hashlib.sha256(payload).hexdigest()
    training_arm = {"control": "ppo", "evo": "epo", "ppo": "ppo", "epo": "epo"}[arm]
    if metadata["arm"] != training_arm or metadata["steps"] != steps or metadata["sha256"] != digest:
        raise ValueError(f"Checkpoint identity, training steps or content differs at {path}")
    return jax.tree_util.tree_map(jnp.asarray, serialization.msgpack_restore(payload)), metadata


def make_rollout(env, model, seed, max_steps):
    """Play fresh worlds with a fixed code through death, timeout, or all 22."""
    from symbolic_map_memory import simulator_state

    reset = jax.vmap(env.reset, (0, None))
    step = jax.vmap(env.step, (0, 0, 0, None))

    @jax.jit
    def rollout(params, world_seeds, gene):
        batch = world_seeds.shape[0]
        keys = jax.vmap(jax.random.PRNGKey)(world_seeds)
        obs, state = reset(keys, env.default_params)
        # Dynamics and action noise are functions of the world and tick. Pairing
        # therefore survives divergent actions, deaths and different batch sizes.
        keys = jax.vmap(lambda k: jax.random.fold_in(k, seed))(keys)
        hidden = jnp.zeros((batch, model.width), dtype=jnp.float32)
        finished = jnp.zeros(batch, dtype=bool)
        genes = jnp.broadcast_to(gene, (1, batch, gene.shape[-1]))
        initial = (jnp.int32(0), obs, state, hidden, finished, jnp.zeros(batch),
                   jnp.zeros(batch, jnp.int32), jnp.zeros((batch, len(ACHIEVEMENTS)), bool),
                   finished, finished, finished)

        def tick(carry):
            tick_id, obs, state, hidden, finished, returns, lengths, achievements, lava, dead, timeout = carry
            step_keys = jax.vmap(lambda k: jax.random.split(jax.random.fold_in(k, tick_id)))(keys)
            hidden, logits, _ = model.apply({"params": params}, hidden, obs[None],
                                             jnp.broadcast_to(tick_id == 0, (1, batch)), genes)
            acts = jax.vmap(jax.random.categorical)(step_keys[:, 0], logits[0])
            obs, state, reward, done, _ = step(step_keys[:, 1], state, acts, env.default_params)
            raw = simulator_state(state)
            active = ~finished
            achievements = jnp.where(active[:, None], raw.achievements, achievements)
            won = achievements.all(axis=-1)
            lost = active & done & ~won
            tile = raw.map[jnp.arange(batch), raw.player_position[:, 0], raw.player_position[:, 1]]
            on_lava = tile == BlockType.LAVA.value
            return (tick_id + 1, obs, state, hidden, finished | done | won,
                    returns + jnp.where(active, reward, 0.), lengths + active, achievements,
                    lava | (lost & on_lava), dead | (lost & ~on_lava & (raw.player_health <= 0)),
                    timeout | (lost & ~on_lava & (raw.player_health > 0)))

        _, _, _, _, ended, returns, lengths, feats, lava, dead, timeout = jax.lax.while_loop(
            lambda c: (c[0] < max_steps) & ~jnp.all(c[4]), tick, initial)
        return dict(all_22=feats.all(-1), nonlava_death=dead, lava_death=lava, timeout=timeout,
                    censored=~ended, n_achievements=feats.sum(-1), length=lengths,
                    original_return=returns, **dict(zip(ACHIEVEMENTS, feats.T, strict=True)))

    return rollout


def paired_bootstrap(diff, seed):
    """Paired-world CI, conditional on the two trained checkpoints."""
    values, counts = np.unique(diff, return_counts=True)
    draws = np.random.default_rng(seed).multinomial(len(diff), counts / len(diff), size=10000)
    return np.quantile((draws @ values) / len(diff), [.025, .975]).tolist()


def summarize(rows, seed):
    policies, paired = {}, {}
    columns = {}
    for arm in ("control", "evo"):
        data = {k: np.array([float(r[f"{arm}_{k}"]) for r in rows]) for k in METRICS}
        if np.any(sum(data[k] for k in OUTCOMES) != 1):
            raise ValueError(f"Terminal causes do not cover the {arm} episodes exactly")
        if (np.any(sum(data[k] for k in ACHIEVEMENTS) != data["n_achievements"])
                or np.any((data["n_achievements"] == len(ACHIEVEMENTS)) != data["all_22"])):
            raise ValueError(f"Achievement flags disagree with completion for {arm}")
        columns[arm] = data
        policies[arm] = {k: int(data[k].sum()) for k in (*OUTCOMES, *ACHIEVEMENTS)}
        policies[arm].update(all_22_pct=100 * data["all_22"].mean(), mean_achievements=data["n_achievements"].mean(),
                             mean_episode_length=data["length"].mean(), mean_native_return=data["original_return"].mean())
    for key in (*OUTCOMES, "n_achievements", *ACHIEVEMENTS):
        diff = columns["evo"][key] - columns["control"][key]
        if key == "n_achievements":
            paired[key] = dict(difference=float(diff.mean()), ci95=paired_bootstrap(diff, seed))
        else:
            evo_only, control_only = int((diff > 0).sum()), int((diff < 0).sum())
            if evo_only + control_only == 0:
                # With no discordant world a resampled interval would collapse to zero.
                # The absolute rate difference cannot exceed the discordance rate.
                limit = 100 * (1 - .05 ** (1 / len(diff)))
                ci = [-limit, limit]
                ci_method = "exact upper bound on probability of disagreement"
            else:
                ci = paired_bootstrap(100 * diff, seed)
                ci_method = "paired-world bootstrap"
            paired[key] = dict(difference_pp=100 * diff.mean(), ci95_pp=ci, ci_method=ci_method,
                               evo_only=evo_only, control_only=control_only)
    return policies, paired


def render_report(summary):
    control, evo = (summary["policies"][k] for k in ("control", "evo"))
    n = summary["worlds"]
    lines = ["# Fresh evolutionary PPO and PPO", "",
             f"Each policy trained for {summary['training_steps']:,} steps and played one attempt on each of "
             f"{n:,} common worlds at temperature 1. EPO deployed its {summary['deployable_context']}.", "",
             "| Outcome | PPO | Evolutionary PPO | Change | Paired 95% interval |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for key, title in (("all_22", "All 22"), ("collect_diamond", "Collected diamond"),
                       ("eat_plant", "Ate a plant"), ("nonlava_death", "Non-lava death before winning"),
                       ("lava_death", "Lava death before winning"), ("timeout", "Timed out before winning")):
        m = summary["paired"][key]
        lo, hi = m["ci95_pp"]
        lines.append(f"| {title} | {control[key]}/{n} ({100*control[key]/n:.2f}%) | "
                     f"{evo[key]}/{n} ({100*evo[key]/n:.2f}%) | {m['difference_pp']:+.2f} pp | "
                     f"[{lo:+.2f}, {hi:+.2f}] pp |")
    a = summary["paired"]["n_achievements"]
    lo, hi = a["ci95"]
    lines += [f"| Mean achievements | {control['mean_achievements']:.2f} | {evo['mean_achievements']:.2f} | "
              f"{a['difference']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |", ""]
    m = summary["paired"]["all_22"]
    lines.append(f"EPO alone won {m['evo_only']} worlds and PPO alone won {m['control_only']}. "
                 "Intervals quantify evaluation-world uncertainty for one training seed pair. "
                 "For metrics on which the policies agree in every world, the interval uses an exact upper bound "
                 "on the probability of disagreement.")
    return "\n".join(lines) + "\n"


def evaluate(args):
    if min(args.max_steps, args.batch_size) < 1 or args.steps < 0:
        raise ValueError("Expected positive episode length and batch size and nonnegative training steps")
    preset = json.loads(args.config.read_text())
    env, model = evaluation_policy(preset)
    panel = world_panel(args.seed, args.worlds)
    params, identity = {}, {}
    for arm, path in (("control", args.control), ("evo", args.evo)):
        params[arm], metadata = load_checkpoint(path, arm, args.steps)
        identity[arm] = dict(path=str(path.resolve()), sha256=metadata["sha256"])
    manifest = dict(training_steps=args.steps, checkpoints=identity, seed=args.seed, worlds=args.worlds,
                    panel_sha256=hashlib.sha256(panel.astype("<u4").tobytes()).hexdigest(),
                    preset_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
                    evaluator_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    temperature=1, attempts_per_world=1,
                    deployable_context=("learned leader embedding" if preset["online"].get("observation_gene")
                                        else "fixed zero master"),
                    max_steps=args.max_steps, stop_at_all_22=True, expect_identical=args.expect_identical)
    args.out.mkdir(parents=True, exist_ok=True)
    config_file = args.out / "evaluation_config.json"
    if config_file.exists() and json.loads(config_file.read_text()) != manifest:
        raise ValueError(f"Different evaluation already exists at {args.out}")
    write_json(config_file, manifest)
    rows_file = args.out / "episodes.csv"
    rows = []
    fields = ["world_seed", *(f"{arm}_{k}" for arm in ("control", "evo") for k in METRICS)]
    if rows_file.exists():
        with rows_file.open(newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != fields:
                raise ValueError("Evaluation episode columns changed")
            rows = list(reader)
        if [int(r["world_seed"]) for r in rows] != panel[:len(rows)].tolist():
            raise ValueError("Evaluation episodes disagree with the registered world panel")
    rollout = make_rollout(env, model, args.seed, args.max_steps)
    genes = {arm: p["embeddings"][0] if "embeddings" in p else jnp.zeros(model.gene_dim, jnp.float32)
             for arm, p in params.items()}
    if args.expect_identical:
        for c, e in zip(jax.tree_util.tree_leaves(params["control"]), jax.tree_util.tree_leaves(params["evo"]), strict=True):
            np.testing.assert_array_equal(c, e)
    for first in range(len(rows), len(panel), args.batch_size):
        seeds = panel[first:first + args.batch_size]
        padded = jnp.asarray(np.resize(seeds, args.batch_size))
        values = {arm: jax.device_get(rollout(p, padded, genes[arm])) for arm, p in params.items()}
        if args.expect_identical:
            for k in METRICS:
                np.testing.assert_array_equal(values["control"][k], values["evo"][k])
        for lane, seed in enumerate(seeds):
            row = {"world_seed": int(seed)}
            for arm in ("control", "evo"):
                for k in METRICS:
                    value = values[arm][k][lane]
                    row[f"{arm}_{k}"] = float(value) if k == "original_return" else int(value)
            rows.append(row)
        tmp = rows_file.with_suffix(".tmp.csv")
        with tmp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(rows_file)
        write_json(args.out / "progress.json", dict(completed_pairs=len(rows), total_pairs=len(panel)))
    policies, paired = summarize(rows, args.seed)
    summary = {**manifest, "policies": policies, "paired": paired}
    (args.out / "comparison.md").write_text(render_report(summary))
    write_json(args.out / "summary.json", summary)
    print(f"{len(rows)} paired worlds at {args.steps:,} steps. PPO won {policies['control']['all_22']}, "
          f"EPO won {policies['evo']['all_22']}.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--evo", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--worlds", required=True, type=int)
    parser.add_argument("--steps", required=True, type=int)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--max-steps", default=10000, type=int)
    parser.add_argument("--expect-identical", action="store_true")
    evaluate(parser.parse_args())
