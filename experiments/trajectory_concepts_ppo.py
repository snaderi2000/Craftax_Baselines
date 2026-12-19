"""Train a goal-selecting PPO manager or per-action PPO on a frozen Craftax trail SRU."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
PARENT_STUDY = ROOT / "concept_mapping/runs/wide_sru_20p2b_fading_trail"
sys.path[:0] = [str(PARENT_STUDY / "trainer"), str(ROOT)]

from craftax.craftax_classic.constants import Achievement, BlockType
from craftax.craftax_env import make_craftax_env_from_name
from flax import linen as nn, serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp

from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from symbolic_map_memory import simulator_state
from symbolic_motion_inputs import with_motion_inputs


def parent_paths():
    study = PARENT_STUDY / "trail/gru"
    checkpoint = json.loads((study / "progress.json").read_text())["final_checkpoint"]
    return study / "inference_config.json", Path(checkpoint)


class FrozenTrail:
    def __init__(self, config_path):
        self.config = json.loads(Path(config_path).read_text())
        self.config["DATA_PARALLEL_DEVICES"] = 1
        if self.config.get("SRU_FADING_TRAIL") != "trail":
            raise ValueError("Expected trained 7x9 fading trail policy")
        self.env = with_motion_inputs(
            make_craftax_env_from_name(self.config["ENV_NAME"], False), self.config)
        self.net = ActorCriticRNN(17, self.config)

    def load(self, checkpoint):
        checkpoint = Path(checkpoint).resolve()
        payload = checkpoint / "default" if (checkpoint / "default").is_dir() else checkpoint
        return ocp.PyTreeCheckpointer().restore(str(payload))["params"]

    def zero_hidden(self, batch):
        return initialize_recurrent_carry(batch, self.config)

    def policy(self, weights, obs, hidden, reset):
        new_hidden, distribution, _ = self.net.apply(weights, hidden, (obs[None], reset[None]))
        logits = distribution.logits[0]
        # Both managers and flat PPO see current history, visible player statistics, and trail.
        features = jnp.concatenate((new_hidden, obs[..., 1323:1345], obs[..., -63:]), -1)
        return new_hidden, logits, features


class Head(nn.Module):
    width: int

    @nn.compact
    def __call__(self, features):
        x = nn.LayerNorm(use_scale=False, use_bias=False)(features)
        x = nn.tanh(nn.Dense(self.width)(x))
        logits = nn.Dense(17, kernel_init=nn.initializers.zeros)(x)
        value = nn.Dense(1, kernel_init=nn.initializers.zeros)(x)[..., 0]
        return logits, value


class Lane(NamedTuple):
    obs: object
    state: object
    hidden: object
    world: object
    done: object


class Transition(NamedTuple):
    features: object
    parent_logits: object
    choice: object
    log_prob: object
    value: object
    reward: object
    continuation: object
    steps: object
    complete: object
    wins: object


def select(mask, yes, no):
    return jax.tree_util.tree_map(
        lambda a, b: jnp.where(mask.reshape(mask.shape + (1,) * (a.ndim - 1)), a, b), yes, no)


def stream_keys(world_keys, t, stream, salt):
    return jax.vmap(lambda key, tick: jax.random.fold_in(
        jax.random.fold_in(jax.random.fold_in(key, salt), stream), tick))(world_keys, t)


def log_probability(logits, choice):
    return jnp.take_along_axis(jax.nn.log_softmax(logits), choice[..., None], axis=-1)[..., 0]


class Simulator:
    def __init__(self, trail, head, settings, kind):
        self.trail, self.head = trail, head
        self.gamma = float(settings["gamma"])
        self.horizon = 1 if kind == "flat" else int(settings["segment_length"])
        self.kind = kind
        self.scale = float(settings["residual_scale"])
        self.reset_batch = jax.vmap(trail.env.reset, in_axes=(0, None))
        self.step_batch = jax.vmap(trail.env.step, in_axes=(0, 0, 0, None))
        if kind == "manager":
            from experiments.trajectory_concepts_offline import worker_residual
            self.worker_residual = worker_residual

    def reset(self, world_keys):
        obs, state = self.reset_batch(world_keys, self.trail.env.default_params)
        return Lane(obs, state, self.trail.zero_hidden(len(world_keys)), world_keys,
                    jnp.zeros(len(world_keys), bool))

    def head_values(self, parent, params, lane):
        h, logits, features = self.trail.policy(parent, lane.obs, lane.hidden, lane.done)
        correction, value = self.head.apply(params, features)
        choices = (logits + correction) if self.kind == "flat" else correction
        return h, logits, features, choices, value

    def decision(self, parent, worker, params, lane, salt):
        raw = simulator_state(lane.state)
        hidden, logits, features, choices, value = self.head_values(parent, params, lane)
        # Flat PPO and all other arms share the primitive-action stream. A separate
        # manager stream keeps exact parent comparisons independent of goal sampling.
        stream = 1 if self.kind == "flat" else 3
        choice = jax.vmap(jax.random.categorical)(stream_keys(lane.world, raw.timestep, stream, salt), choices)
        lp = log_probability(choices, choice)
        active = ~lane.done
        zeros = jnp.zeros_like(value)
        def primitive(current, h, parent_logits):
            tick = simulator_state(current.state).timestep
            if self.kind == "flat":
                action = choice
            else:
                action_logits = parent_logits
                if self.kind == "manager":
                    # 16 is the exact, always available unmodified SRU policy.
                    delta = self.worker_residual(worker, current.obs[..., :1345], jnp.where(choice == 16, -1, choice))
                    action_logits = action_logits + self.scale * delta
                action = jax.vmap(jax.random.categorical)(stream_keys(current.world, tick, 1, salt), action_logits)
            obs, state, reward, done, _ = self.step_batch(
                stream_keys(current.world, tick, 2, salt), current.state, action, self.trail.env.default_params)
            running = ~current.done
            candidate = Lane(obs, state, h, current.world, done)
            return select(running, candidate, current), jnp.where(running, reward, 0.), running.astype(jnp.int32)
        next_lane, reward, steps = primitive(lane, hidden, logits)
        if self.horizon > 1:
            def rest(carry, offset):
                current, total, count = carry
                h, parent_logits, _ = self.trail.policy(parent, current.obs, current.hidden, current.done)
                successor, r, n = primitive(current, h, parent_logits)
                return (successor, total + self.gamma ** offset * r, count + n), None
            (next_lane, reward, steps), _ = jax.lax.scan(
                rest, (next_lane, reward, steps), jnp.arange(1, self.horizon))
        done = next_lane.done & active
        won = simulator_state(next_lane.state).achievements.all(-1) & done
        cont = jnp.where(next_lane.done, zeros, self.gamma ** steps)
        return next_lane, Transition(features, logits, choice, lp, value, reward, cont, steps, done, won)

    def collect(self, parent, worker, params, lane, segments, salt):
        def macro(current, _):
            new, transition = self.decision(parent, worker, params, current, salt)
            def reset_ended(f):
                # Fresh ordinary map per ended lane, derived from that lane's previous world.
                fresh_keys = jax.vmap(lambda key: jax.random.fold_in(key, 114059))(f.world)
                return select(f.done, self.reset(fresh_keys), f)
            new = jax.lax.cond(new.done.any(), reset_ended, lambda f: f, new)
            return new, transition
        new, transitions = jax.lax.scan(macro, lane, None, length=segments)
        bootstrap = self.head_values(parent, params, new)[-1]
        return new, transitions, bootstrap

    def episode_batch(self, parent, worker, params, world_keys, salt, max_steps):
        lane = self.reset(world_keys)
        # Natural terminal transitions, including the ordinary 10,000-step timeout.
        def unfinished(f):
            return ((~f.done) & (simulator_state(f.state).timestep < max_steps)).any()
        def macro(f):
            return self.decision(parent, worker, params, f, salt)[0]
        final = jax.lax.while_loop(unfinished, macro, lane)
        raw = simulator_state(final.state)
        index = jnp.arange(len(world_keys))
        row, col = raw.player_position.T
        lava = raw.map[index, row, col] == BlockType.LAVA.value
        return raw.achievements, raw.timestep, final.done, lava, raw.player_health


def make_update(head, settings, flat):
    epochs, minibatches = settings["update_epochs"], settings["minibatches"]
    lam = settings["flat_gae_lambda"] if flat else settings["gae_lambda"]
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(settings["learning_rate"], eps=1e-5))

    def update(params, opt_state, transitions, bootstrap, key):
        def gae(carry, row):
            next_value, last_advantage = carry
            difference = row.reward + row.continuation * next_value - row.value
            advantage = difference + row.continuation * lam * last_advantage
            return (row.value, advantage), advantage
        _, advantage = jax.lax.scan(gae, (bootstrap, jnp.zeros_like(bootstrap)), transitions, reverse=True)
        targets = advantage + transitions.value
        arrays = (transitions.features, transitions.parent_logits, transitions.choice,
                  transitions.log_prob, transitions.value, advantage, targets)
        data = tuple(x.reshape((-1,) + x.shape[2:]) for x in arrays)
        count = data[0].shape[0]
        def epoch(carry, _):
            p, s, key = carry
            key, shuffle_key = jax.random.split(key)
            indices = jax.random.permutation(shuffle_key, count).reshape((minibatches, -1))
            def batch(pair, idx):
                p, s = pair
                features, parent_logits, choice, lp_old, value_old, advantages, target = (x[idx] for x in data)
                advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                def objective(p):
                    logits, value = head.apply(p, features)
                    if flat:
                        logits = logits + parent_logits
                    logp = log_probability(logits, choice)
                    ratio = jnp.exp(logp - lp_old)
                    clip = settings["clip_eps"]
                    policy = -jnp.minimum(ratio * advantages, ratio.clip(1-clip, 1+clip) * advantages).mean()
                    clipped_value = value_old + (value - value_old).clip(-clip, clip)
                    critic = .5 * jnp.maximum((value-target)**2, (clipped_value-target)**2).mean()
                    entropy = -(jax.nn.softmax(logits) * jax.nn.log_softmax(logits)).sum(-1).mean()
                    loss = policy + settings["value_coef"] * critic - settings["entropy_coef"] * entropy
                    return loss, jnp.stack((loss, policy, critic, entropy))
                (_, metrics), grad = jax.value_and_grad(objective, has_aux=True)(p)
                updates, s = opt.update(grad, s, p)
                return (optax.apply_updates(p, updates), s), metrics
            (p, s), metrics = jax.lax.scan(batch, (p, s), indices)
            return (p, s, key), metrics.mean(0)
        (p, s, _), metrics = jax.lax.scan(epoch, (params, opt_state, key), None, length=epochs)
        return p, s, metrics.mean(0)
    return opt, jax.jit(update)

DEFAULTS = dict(
    num_envs=256, num_segments=8, segment_length=20, max_steps=10_000_000,
    checkpoints=[2_500_000, 5_000_000], eval_worlds=1024, intermediate_worlds=256,
    eval_batch=128, eval_seed=4281106, eval_max_steps=10000, world_seeds_file=None,
    learning_rate=1e-4, gamma=.997, gae_lambda=.90, flat_gae_lambda=.95,
    width=64, clip_eps=.2, entropy_coef=.01, value_coef=.5, residual_scale=1.,
    update_epochs=4, minibatches=8, max_hours=8, log_every=10,
)


def write_atomic(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def write_json(path, value):
    write_atomic(path, (json.dumps(value, indent=2, allow_nan=False) + "\n").encode())


def world_panel(cfg):
    if cfg["world_seeds_file"]:
        data = json.loads(Path(cfg["world_seeds_file"]).read_text())
        seeds = np.asarray(data["world_seeds"] if isinstance(data, dict) else data, np.uint32)
    else:
        seeds = np.random.default_rng(cfg["eval_seed"]).integers(
            0, 2**32, size=cfg["eval_worlds"], dtype=np.uint32)
    seeds = seeds[:cfg["eval_worlds"]]
    if len(seeds) != cfg["eval_worlds"] or len(np.unique(seeds)) != len(seeds):
        raise ValueError("Evaluation panel needs the requested number of distinct worlds")
    return seeds


def evaluate(out, runner, parent, worker, params, panel, cfg, checkpoint_steps, target_steps):
    out.mkdir(parents=True, exist_ok=True)
    summary_file = out / "summary.json"
    if summary_file.exists():
        existing = json.loads(summary_file.read_text())
        if existing["worlds"] != len(panel) or existing["training_steps"] != checkpoint_steps:
            raise ValueError(f"Incompatible completed evaluation: {out}")
        return existing
    data_file = out / "episodes.csv"
    rows = []
    if data_file.exists():
        with data_file.open() as input_file:
            rows = list(csv.DictReader(input_file))
        if [int(r["world_seed"]) for r in rows] != panel[:len(rows)].tolist():
            raise ValueError(f"Partial evaluation has a different world ordering: {out}")
    names = [a.name.lower() for a in sorted(Achievement, key=lambda a: a.value)]
    fields = ["world_seed", "all_22", "length", "terminal", "lava", "nonlava_death", "timeout", *names]
    for start in range(len(rows), len(panel), cfg["eval_batch"]):
        ids = panel[start:start+cfg["eval_batch"]]
        padded = np.resize(ids, cfg["eval_batch"])
        keys = jax.vmap(jax.random.PRNGKey)(jnp.asarray(padded))
        flags, length, terminal, lava, health = jax.device_get(runner(parent, worker, params, keys))
        batch_rows = []
        for i, seed in enumerate(ids):
            is_dead = bool(terminal[i] and (lava[i] or health[i] <= 0))
            batch_rows.append(dict(
                world_seed=int(seed), all_22=int(flags[i].all()), length=int(length[i]),
                terminal=int(terminal[i]), lava=int(terminal[i] and lava[i]),
                nonlava_death=int(is_dead and not lava[i]), timeout=int(terminal[i] and not is_dead),
                **dict(zip(names, map(int, flags[i])))))
        rows.extend(batch_rows)
        # Replace instead of appending, so an interrupted job resumes at a complete batch.
        temp = data_file.with_suffix(".tmp.csv")
        with temp.open("w", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(data_file)
        write_json(out / "progress.json", dict(completed=len(rows), total=len(panel), updated=time.time()))
    summary = dict(training_steps=checkpoint_steps, actual_steps=checkpoint_steps, target_steps=target_steps, worlds=len(rows),
                   all_22=sum(int(r["all_22"]) for r in rows), terminal=sum(int(r["terminal"]) for r in rows),
                   achievement_counts={k:sum(int(r[k]) for r in rows) for k in names},
                   mean_length=float(np.mean([int(r["length"]) for r in rows])),
                   eval_seed=cfg["eval_seed"], eval_max_steps=cfg["eval_max_steps"],
                   evaluation_interactions=sum(int(r["length"]) for r in rows),
                   regular_reset=True, updated=time.time())
    write_json(summary_file, summary)
    return summary


def check_settings(cfg, flat):
    positive = ("num_envs", "num_segments", "segment_length", "max_steps", "eval_worlds",
                "intermediate_worlds", "eval_batch", "eval_max_steps", "update_epochs",
                "minibatches", "learning_rate", "width", "log_every", "max_hours")
    if any(cfg[k] <= 0 for k in positive):
        raise ValueError("All counts, LR and time budget must be positive")
    if cfg["intermediate_worlds"] > cfg["eval_worlds"]:
        raise ValueError("Intermediate panel must fit inside full panel")
    if not 0 < cfg["gamma"] <= 1 or not 0 <= cfg["gae_lambda"] <= 1 or not 0 <= cfg["flat_gae_lambda"] <= 1:
        raise ValueError("Invalid discount/GAE")
    if not flat and cfg["eval_max_steps"] % cfg["segment_length"]:
        raise ValueError("Episode evaluation limit must align with the command horizon")
    decisions = cfg["num_envs"] * cfg["num_segments"] * (cfg["segment_length"] if flat else 1)
    if decisions % cfg["minibatches"]:
        raise ValueError("Number of decisions per rollout must be divisible by minibatches")


def run(args):
    raw = json.loads(args.config.read_text())
    settings = {**DEFAULTS, **raw.get("online", {})}
    if os.environ.get("TRAJECTORY_REQUIRE_GPU") == "1" and jax.default_backend() != "gpu":
        raise RuntimeError("TRAJECTORY_REQUIRE_GPU=1 and JAX has no GPU backend")
    kind = "parent" if args.mode == "parent" else "flat" if args.flat else "manager"
    if args.mode == "smoke":
        settings.update(num_envs=2, num_segments=2, segment_length=2, max_steps=12,
                        checkpoints=[], eval_worlds=2, intermediate_worlds=2, eval_batch=2,
                        eval_max_steps=4, update_epochs=1, minibatches=1, log_every=1, max_hours=1)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    check_settings(settings, args.flat)
    config_path, checkpoint_path = parent_paths()
    trail = FrozenTrail(raw.get("parent_config", config_path))
    checkpoint_path = Path(raw.get("parent_checkpoint", checkpoint_path))
    fingerprint = dict(
        kind=kind, seed=args.seed, settings=settings, parent_config=trail.config,
        parent_checkpoint=str(checkpoint_path.resolve()),
        worker_sha256=hashlib.sha256(args.worker.read_bytes()).hexdigest() if kind == "manager" else None)
    manifest = out / "run.json"
    if manifest.exists() and json.loads(manifest.read_text()) != fingerprint:
        raise ValueError(f"Output directory belongs to a different job: {out}")
    write_json(manifest, fingerprint)
    start_time = time.monotonic()
    def status(stage, **kwargs):
        write_json(out / "progress.json", {**kwargs, "stage":stage, "updated":time.time()})
        print(stage, kwargs, flush=True)
    status("loading", kind=kind)
    parent = trail.load(checkpoint_path)
    worker = {}
    if kind == "manager":
        from experiments.trajectory_concepts_offline import load_worker
        worker = load_worker(args.worker)
    model = Head(settings["width"])
    sim = Simulator(trail, model, settings, kind)
    feat_size = trail.config["LAYER_SIZE"] + 22 + 63
    params = model.init(jax.random.PRNGKey(args.seed), jnp.zeros((1, feat_size)))
    opt, update = make_update(model, settings, args.flat)
    opt_state = opt.init(params)
    panel = world_panel(settings)
    eval_runner = jax.jit(lambda p, w, m, worlds: sim.episode_batch(
        p, w, m, worlds, settings["eval_seed"], settings["eval_max_steps"]))
    train_steps, num_updates = 0, 0
    resume = out / "latest.json"
    def snapshot():
        relative = f"checkpoints/{train_steps}.msgpack"
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, serialization.to_bytes((params, opt_state)))
        write_json(resume, dict(steps=train_steps, updates=num_updates, checkpoint=relative))
    if resume.exists():
        last = json.loads(resume.read_text())
        train_steps, num_updates = last["steps"], last["updates"]
        params, opt_state = serialization.from_bytes((params, opt_state), (out / last["checkpoint"]).read_bytes())
    if kind == "parent" or args.mode == "eval":
        if kind != "parent" and not resume.exists():
            raise ValueError("Evaluation mode requires a manager/flat checkpoint")
        result = evaluate(out / "evaluation" / str(train_steps), eval_runner, parent, worker, params,
                          panel, settings, train_steps, train_steps)
        status("complete", **result)
        return
    # Pending evaluations are replayable from weights even if the process exits during evaluation.
    milestones = sorted(set([0, *(int(i) for i in settings["checkpoints"]
                              if 0 < i < settings["max_steps"]), settings["max_steps"]]))
    def evaluate_due(previous_steps):
        for milestone in milestones:
            if previous_steps < milestone <= train_steps:
                count = len(panel) if milestone == settings["max_steps"] else settings["intermediate_worlds"]
                status("evaluation", training_steps=train_steps, target_steps=milestone, worlds=count)
                evaluate(out / "evaluation" / str(milestone), eval_runner, parent, worker, params,
                         panel[:count], settings, train_steps, milestone)
    if train_steps == 0:
        snapshot()
        evaluate_due(-1)
    else:
        # Only scheduled checkpoints produce latest.json, except a resumable time cap.
        skipped = [m for m in milestones if m <= train_steps and not (out / "evaluation" / str(m) / "summary.json").exists()]
        if skipped:
            evaluate_due(min(skipped)-1)
    if train_steps >= settings["max_steps"]:
        status("complete", training_steps=train_steps, updates=num_updates)
        return
    batch = settings["num_envs"]
    # On restart, restore the optimizer and model and draw fresh environments and recurrent carries.
    training_key = jax.random.fold_in(jax.random.PRNGKey(args.seed), num_updates)
    training_worlds = jax.random.split(jax.random.fold_in(training_key, 7812), batch)
    lane = jax.jit(sim.reset)(training_worlds)
    segments = settings["num_segments"] * (settings["segment_length"] if args.flat else 1)
    collect = jax.jit(lambda p, w, m, states: sim.collect(p, w, m, states, segments, args.seed))
    status("training", training_steps=train_steps, updates=num_updates)
    while train_steps < settings["max_steps"]:
        previous = train_steps
        lane, rows, bootstrap = collect(parent, worker, params, lane)
        params, opt_state, metrics = update(
            params, opt_state, rows, bootstrap, jax.random.fold_in(jax.random.PRNGKey(args.seed), num_updates))
        metrics, valid_steps, ends, wins = jax.device_get(
            (metrics, rows.steps.sum(), rows.complete.sum(), rows.wins.sum()))
        if not np.isfinite(metrics).all():
            raise FloatingPointError(f"Non-finite PPO metrics on update {num_updates}: {metrics}")
        train_steps += int(valid_steps)
        num_updates += 1
        log = dict(training_steps=train_steps, updates=num_updates, ends=int(ends), wins=int(wins),
                   loss=float(metrics[0]), policy_loss=float(metrics[1]), value_loss=float(metrics[2]),
                   entropy=float(metrics[3]), updated=time.time())
        if num_updates % settings["log_every"] == 0 or num_updates == 1:
            with (out / "training.jsonl").open("a") as target:
                target.write(json.dumps(log, allow_nan=False) + "\n")
            status("training", **{k:v for k,v in log.items() if k != "updated"})
        if any(previous < m <= train_steps for m in milestones):
            snapshot()
            evaluate_due(previous)
        if time.monotonic() - start_time >= settings["max_hours"] * 3600 and train_steps < settings["max_steps"]:
            snapshot()
            status("time_limit", training_steps=train_steps, updates=num_updates)
            return
    if args.mode == "smoke":
        last = json.loads(resume.read_text())
        check, _ = serialization.from_bytes((params, opt_state), (out / last["checkpoint"]).read_bytes())
        if not all(np.array_equal(a,b) for a,b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(check))):
            raise RuntimeError("Manager checkpoint round trip failed")
    status("complete", training_steps=train_steps, updates=num_updates)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--worker", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--flat", action="store_true")
    parser.add_argument("--mode", choices=["train", "eval", "parent", "smoke"], default="train")
    args = parser.parse_args()
    if args.mode != "parent" and not args.flat and args.worker is None:
        parser.error("--worker is required for a goal manager")
    # A detached retry and a live job must never write the same training directory.
    import fcntl
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
