"""Compare replacement and continued memory cells using the frozen 20.5B trail policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from typing import NamedTuple

from experiments.trajectory_concepts_ppo import (
    FrozenTrail, evaluate, log_probability, select, stream_keys, world_panel,
    write_atomic, write_json,
)

from craftax.craftax_classic.constants import BlockType
from craftax.craftax_env import make_craftax_env_from_name
from flax import linen as nn, serialization
from flax import jax_utils
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.gtrxl_memory import GTrXLMemory, initial_cache
from fused_sru import run_sru
from models.sru_gru import ResidualDecisionHead
from ppo_rnn_og import ScannedRNN
from sparse_resets import SparseResetBatch
from symbolic_map_memory import simulator_state
from symbolic_motion_inputs import with_motion_inputs
from wrappers import AutoResetEnvWrapper, ClassicLavaPenaltyWrapper


class Features(NamedTuple):
    observation: object
    memory_input: object


class Stream(NamedTuple):
    obs: object
    state: object
    memory: object
    teacher_memory: object
    reset: object
    key: object


class Rollout(NamedTuple):
    observation: object
    memory_input: object
    reset: object
    action: object
    log_prob: object
    value: object
    reward: object
    done: object
    teacher_output: object
    teacher_logits: object
    teacher_value: object


class MemoryPolicy:
    """Frozen original encoder, motion/trail inputs and actor/critic. Only `core` is optimized."""

    def __init__(self, arm, settings):
        self.arm = arm
        self.width = settings["width"]
        self.length = settings["memory_length"]
        self.transformer = GTrXLMemory(width=self.width, heads=settings["heads"],
                                       memory_length=self.length)
        self.actor = ResidualDecisionHead(1024, 17, .01)
        self.critic = ResidualDecisionHead(1024, 1, 1.)

    def initialize(self, key, parent):
        if self.arm == "sru":
            return parent["ScannedRNN_0"]
        example = jnp.zeros((1, 1, 1024))
        resets = jnp.ones((1, 1), bool)
        if self.arm == "fresh_sru":
            return ScannedRNN(spatial_gate=True).init(
                key, jnp.zeros((1, 1024)), (example, resets))["params"]
        memory_key, readout_key = jax.random.split(key)
        return {
            "memory": self.transformer.init(memory_key, self.zero(1), example, resets)["params"],
            "readout": nn.Dense(1024).init(readout_key, jnp.zeros((1, self.width)))["params"],
        }

    def zero(self, batch):
        if self.arm == "gtrxl":
            return initial_cache(batch, width=self.width, memory_length=self.length)
        return jnp.zeros((batch, 1024), jnp.float32)

    def encode(self, parent, obs):
        # Preserve the parent computation order, including the trained trail kernel.
        feat = nn.Dense(1024).apply({"params": parent["Dense_0"]}, obs[..., :-63])
        feat = nn.relu(feat + obs[..., -63:] @ parent["trail_weights"])
        normalized = nn.LayerNorm().apply({"params": parent["memory_input_norm"]}, feat)
        projected = nn.Dense(1024).apply({"params": parent["memory_input"]}, normalized)
        return Features(feat, nn.relu(projected))

    def remember(self, core, state, features, resets, erased=False):
        if self.arm == "gtrxl":
            state, output = self.transformer.apply(
                {"params": core["memory"]}, state, features, resets, erase_history=erased)
            return state, nn.Dense(1024).apply({"params": core["readout"]}, output)
        effective = jnp.ones_like(resets) if erased else resets
        return run_sru(core, state, features, effective)

    def decide(self, parent, observation, memory):
        x = jnp.concatenate((observation, nn.relu(memory)), axis=-1)
        logits = self.actor.apply({"params": parent["actor_head"]}, x)
        value = self.critic.apply({"params": parent["critic_head"]}, x)[..., 0]
        return logits, value


def make_env(configuration):
    # Exactly the parent's training objective, ordinary world distribution and episode length.
    if configuration["LAVA_PENALTY"] != 2 or configuration["DIAMOND_REWARD"] != 1 or configuration["PLANT_REWARD"] != 1:
        raise ValueError("Expected the trail checkpoint's native objective with terminal lava -2")
    env = make_craftax_env_from_name(configuration["ENV_NAME"], False)
    return with_motion_inputs(ClassicLavaPenaltyWrapper(env, 2.), configuration)


def make_collection(policy, cfg, env, batch):
    sparse = SparseResetBatch(AutoResetEnvWrapper(env), batch)
    reset_batch = jax.vmap(env.reset, (0, None))

    def reset(key):
        key, worlds = jax.random.split(key)
        obs, state = reset_batch(jax.random.split(worlds, batch), env.default_params)
        return Stream(obs, state, policy.zero(batch), jnp.zeros((batch, 1024)),
                      jnp.ones(batch, bool), key)

    def collect(stream, parent, core, distill):
        def tick(stream, _):
            key, action_key, step_key = jax.random.split(stream.key, 3)
            features = policy.encode(parent, stream.obs)
            resets = stream.reset[None]
            mem, encoded = policy.remember(core, stream.memory, features.memory_input[None], resets)
            teacher_state = stream.teacher_memory
            if distill:
                teacher_state, teacher_out = run_sru(
                    parent["ScannedRNN_0"], teacher_state, features.memory_input[None], resets)
                teacher_out = teacher_out[0]
                logits, value = policy.decide(parent, features.observation, teacher_out)
                teacher_logits, teacher_value = logits, value
            else:
                logits, value = policy.decide(parent, features.observation, encoded[0])
                teacher_out = jnp.empty((batch, 0))
                teacher_logits = jnp.empty((batch, 0))
                teacher_value = jnp.zeros_like(value)
            action = jax.random.categorical(action_key, logits)
            obs, state, reward, done, _ = sparse.step_local(
                jax.random.split(step_key, batch), stream.state, action, env.default_params)
            row = Rollout(*features, stream.reset, action, log_probability(logits, action),
                          value, reward, done, teacher_out, teacher_logits, teacher_value)
            return Stream(obs, state, mem, teacher_state, done, key), row

        next_stream, rows = jax.lax.scan(tick, stream, None, length=cfg["num_steps"])
        if distill:
            bootstrap = jnp.zeros_like(rows.value[-1])
        else:
            enc = policy.encode(parent, next_stream.obs)
            _, out = policy.remember(core, next_stream.memory, enc.memory_input[None], next_stream.reset[None])
            _, bootstrap = policy.decide(parent, enc.observation, out[0])
        return next_stream, rows, bootstrap
    return reset, collect


def advantages(rows, bootstrap, cfg):
    def reverse(carry, args):
        value_next, advantage_next = carry
        reward, done, value = args
        discount = cfg["gamma"] * (1. - done)
        delta = reward + discount * value_next - value
        adv = delta + discount * cfg["gae_lambda"] * advantage_next
        return (value, adv), adv
    _, adv = jax.lax.scan(reverse, (bootstrap, jnp.zeros_like(bootstrap)),
                          (rows.reward, rows.done, rows.value), reverse=True)
    return adv, rows.value + adv


def make_update(policy, cfg, env, batch, distill=False):
    reset, collect = make_collection(policy, cfg, env, batch)
    rate = cfg["distill_learning_rate"] if distill else cfg["learning_rate"]
    optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adam(rate, eps=1e-5))

    def update(parent, core, optimizer_state, stream):
        initial_cache = stream.memory
        stream, rows, bootstrap = collect(stream, parent, core, distill)
        adv, target = advantages(rows, bootstrap, cfg)

        def epoch(carry, _):
            core, optimizer_state, key = carry
            key, shuffle_key = jax.random.split(key)
            # Every lane stays intact across all steps of a recurrent minibatch.
            batches = jax.random.permutation(shuffle_key, batch).reshape(cfg["minibatches"], -1)

            def minibatch(pair, indexes):
                core, optimizer_state = pair
                data, adv_sample, target_sample = jax.tree_util.tree_map(
                    lambda x: x[:, indexes], (rows, adv, target))
                start = jax.tree_util.tree_map(lambda x: x[indexes], initial_cache)

                def loss_fn(params):
                    _, encoded = policy.remember(params, start, data.memory_input, data.reset)
                    logits, value = policy.decide(parent, data.observation, encoded)
                    if distill:
                        prob = jax.nn.softmax(data.teacher_logits)
                        kl = jnp.mean(jnp.sum(prob * (jax.nn.log_softmax(data.teacher_logits)
                                                      - jax.nn.log_softmax(logits)), axis=-1))
                        memory_loss = jnp.mean(jnp.square(encoded - data.teacher_output))
                        value_loss = jnp.mean(jnp.square(value - data.teacher_value))
                        loss = kl + memory_loss + .1 * value_loss
                        return loss, jnp.stack((loss, kl, memory_loss, value_loss, jnp.zeros(())))
                    logp = log_probability(logits, data.action)
                    ratio = jnp.exp(logp - data.log_prob)
                    a = (adv_sample - adv_sample.mean()) / (adv_sample.std() + 1e-8)
                    eps = cfg["clip_eps"]
                    pi_loss = -jnp.minimum(ratio * a, jnp.clip(ratio, 1. - eps, 1. + eps) * a).mean()
                    clipped_v = data.value + jnp.clip(value - data.value, -eps, eps)
                    vf_loss = .5 * jnp.maximum((value-target_sample)**2, (clipped_v-target_sample)**2).mean()
                    entropy = -jnp.sum(jax.nn.softmax(logits) * jax.nn.log_softmax(logits), axis=-1).mean()
                    loss = pi_loss + cfg["value_coef"] * vf_loss - cfg["entropy_coef"] * entropy
                    approx_kl = ((ratio - 1.) - (logp - data.log_prob)).mean()
                    return loss, jnp.stack((loss, pi_loss, vf_loss, entropy, approx_kl))

                (_, metrics), grad = jax.value_and_grad(loss_fn, has_aux=True)(core)
                grad = jax.lax.pmean(grad, "devices")
                updates, optimizer_state = optimizer.update(grad, optimizer_state, core)
                return (optax.apply_updates(core, updates), optimizer_state), metrics

            (core, optimizer_state), metrics = jax.lax.scan(minibatch, (core, optimizer_state), batches)
            return (core, optimizer_state, key), metrics.mean(0)

        # Keep the environment/action RNG common across arms and independent of optimizer shuffling.
        shuffle = jax.random.fold_in(stream.key, 47901)
        (core, optimizer_state, _), metrics = jax.lax.scan(
            epoch, (core, optimizer_state, shuffle), None, length=cfg["update_epochs"])
        return core, optimizer_state, stream, jax.lax.pmean(metrics.mean(0), "devices")

    return jax.pmap(reset), jax.pmap(update, axis_name="devices"), optimizer


def make_evaluator(policy, env, cfg, erased):
    reset = jax.vmap(env.reset, (0, None))
    step = jax.vmap(env.step, (0, 0, 0, None))
    cap = cfg["eval_max_steps"]
    salt = cfg["eval_seed"]

    @jax.jit
    def run(parent, unused, core, keys):
        obs, state = reset(keys, env.default_params)
        frame = (obs, state, policy.zero(len(keys)), jnp.zeros(len(keys), bool))

        def active(frame):
            _, state, _, done = frame
            return ((~done) & (simulator_state(state).timestep < cap)).any()

        def tick(frame):
            obs, state, cache, done = frame
            features = policy.encode(parent, obs)
            cache, out = policy.remember(core, cache, features.memory_input[None], done[None], erased)
            logits, _ = policy.decide(parent, features.observation, out[0])
            t = simulator_state(state).timestep
            act = jax.vmap(jax.random.categorical)(stream_keys(keys, t, 1, salt), logits)
            obs, state, _, ended, _ = step(stream_keys(keys, t, 2, salt), state, act, env.default_params)
            return select(~done, (obs, state, cache, ended), frame)

        _, state, _, done = jax.lax.while_loop(active, tick, frame)
        raw = simulator_state(state)
        i, j = raw.player_position.T
        lava = raw.map[jnp.arange(len(keys)), i, j] == BlockType.LAVA.value
        return raw.achievements, raw.timestep, done, lava, raw.player_health

    return run


DEFAULTS = dict(num_envs=512, num_steps=64, minibatches=8, update_epochs=4,
                max_steps=1_000_000_000, checkpoints=[100_000_000, 500_000_000],
                learning_rate=3e-5, distill_learning_rate=3e-4, distill_steps=2_097_152,
                gamma=.99, gae_lambda=.8, clip_eps=.2, value_coef=.5, entropy_coef=.01,
                width=96, heads=4, memory_length=64, eval_worlds=2048, intermediate_worlds=256,
                eval_batch=64, eval_max_steps=10000, eval_seed=208711, log_every=20,
                world_seeds_file=None, evaluate_erased=True)


def check_settings(cfg, devices):
    for k in ("num_envs", "num_steps", "minibatches", "update_epochs", "max_steps", "eval_worlds",
              "intermediate_worlds", "eval_batch", "eval_max_steps", "log_every", "width", "heads",
              "memory_length", "learning_rate", "distill_learning_rate", "clip_eps"):
        if cfg[k] <= 0:
            raise ValueError(f"{k} must be positive")
    if cfg["num_envs"] % (devices * cfg["minibatches"]) or cfg["width"] % cfg["heads"]:
        raise ValueError("Uneven PPO sequence shards/minibatches or attention heads")
    if cfg["distill_steps"] < 0 or cfg["distill_steps"] % (cfg["num_envs"] * cfg["num_steps"]):
        raise ValueError("Teacher budget must be a nonnegative whole count of global rollouts")
    if cfg["intermediate_worlds"] > cfg["eval_worlds"]:
        raise ValueError("Intermediate panel must fit inside final panel")


def verify_parent(trail, variables, parent):
    """A continued SRU must reproduce the saved Flax model on real reset inputs."""
    policy = MemoryPolicy("sru", DEFAULTS)
    obs, _ = jax.jit(jax.vmap(trail.env.reset, (0, None)))(
        jax.random.split(jax.random.PRNGKey(3683), 2), trail.env.default_params)
    initial = trail.zero_hidden(2)
    observations = jnp.stack((obs, obs[::-1], obs), axis=0)
    resets = jnp.array([[True,True],[False,False],[True,False]])
    original, distribution, value_ref = trail.net.apply(variables, initial, (observations, resets))
    enc = policy.encode(parent, observations)
    end, out = policy.remember(parent["ScannedRNN_0"], initial, enc.memory_input, resets)
    logits, value = policy.decide(parent, enc.observation, out)
    differences = [
        float(jnp.max(jnp.abs(x-y))) for x,y in
        [(original,end), (jax.nn.softmax(distribution.logits),jax.nn.softmax(logits)), (value_ref,value)]]
    if not np.isfinite(differences).all() or max(differences) > 1e-4:
        raise ValueError(f"Transfer failed original SRU output equivalence: {differences}")
    return dict(zip(("hidden_max_abs", "action_probability_max_abs", "value_max_abs"), differences))


def run(args):
    cfg_input = json.loads(args.config.read_text())
    cfg = {**DEFAULTS, **cfg_input.get("online", {})}
    devices = jax.local_device_count()
    if args.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("GPU execution required")
    if args.smoke:
        cfg.update(num_envs=2*devices, num_steps=2, minibatches=1, update_epochs=1,
                   max_steps=8*devices, distill_steps=4*devices, checkpoints=[4*devices],
                   eval_worlds=2, intermediate_worlds=2, eval_batch=2, eval_max_steps=4, log_every=1,
                   world_seeds_file=None)
    check_settings(cfg, devices)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    config_path, checkpoint = [Path(cfg_input[k]).resolve() for k in ("parent_config", "parent_checkpoint")]
    fingerprint_data = {"settings": cfg, "parent_config": str(config_path),
                        "parent_checkpoint": str(checkpoint), "arm": args.arm, "seed": args.seed,
                        "devices": devices, "smoke": args.smoke}
    signature = hashlib.sha256(json.dumps(fingerprint_data, sort_keys=True).encode()).hexdigest()
    spec = out / "configuration.json"
    if spec.exists() and json.loads(spec.read_text())["signature"] != signature:
        raise ValueError("Incompatible job configuration in existing output directory")
    write_json(spec, {**fingerprint_data, "signature":signature})
    n = cfg["num_envs"] * cfg["num_steps"]
    budget = cfg["max_steps"]
    params_dir = out / "checkpoints"
    params_dir.mkdir(exist_ok=True)
    manifest_file = out / "latest.json"
    manifest = json.loads(manifest_file.read_text()) if manifest_file.exists() else {}
    def status(stage, steps=0, teacher_steps=0, **metrics):
        record = dict(stage=stage, steps=steps, distill_steps=teacher_steps,
                      step_target=budget, pid=os.getpid(), updated=time.time(), **metrics)
        write_json(out / "progress.json", record)
        print(json.dumps(record, allow_nan=False), flush=True)

    trail = FrozenTrail(config_path)
    variables = trail.load(checkpoint)
    parent = jax.tree_util.tree_map(jnp.asarray, variables["params"])
    if not (trail.config.get("SRU_RESIDUAL_ACTOR_CRITIC") and trail.config["LAYER_SIZE"] == 1024):
        raise ValueError("Only the 1024-wide residual trail parent supports this swap")
    env = make_env(trail.config)
    policy = MemoryPolicy(args.arm, cfg)
    core = policy.initialize(jax.random.PRNGKey(args.seed), parent)
    if not (out / "transfer.json").exists():
        if not args.evaluate:
            status("validating parent")
        parity = verify_parent(trail, variables, parent)
        write_json(out / "transfer.json", {**parity, "frozen_parent": str(checkpoint),
                   "optimizer_reset":True, "trainable_parameters": sum(x.size for x in jax.tree_util.tree_leaves(core)),
                   "distill_objective": "action KL + memory MSE + 0.1 * critic MSE",
                   "teacher_behavior": "untouched parent; shared teacher environment/action seeds per arm"})
    eval_panel = world_panel(cfg)
    eval_intact = make_evaluator(policy, env, cfg, False)
    eval_erased = make_evaluator(policy, env, cfg, True)
    def assess(core, label, actual, target, final=False, erased=False):
        panel = eval_panel if final else eval_panel[:cfg["intermediate_worlds"]]
        return evaluate(out / "evaluation" / str(label), eval_erased if erased else eval_intact,
                        parent, None, core, panel, cfg, actual, target)

    def path_for(label):
        return params_dir / f"core_{label}.msgpack"

    def save_core(label, tree):
        write_atomic(path_for(label), serialization.to_bytes(jax.device_get(tree)))

    def load_core(label, template):
        return jax.tree_util.tree_map(jnp.asarray,
                serialization.from_bytes(template, path_for(label).read_bytes()))

    if args.evaluate:
        label = args.at_steps if args.at_steps is not None else str(budget)
        actual = 0 if label in ("initial","0") else int(np.ceil(int(label) / n)) * n
        check = load_core(label, core)
        erased = args.evaluate == "erased"
        assess(check, f"erased_{label}" if erased else label, actual,
               0 if label == "initial" else int(label), final=(label == str(budget)), erased=erased)
        return

    if manifest.get("stage") == "complete" and (out / "evaluation" / str(budget) / "summary.json").exists():
        if not cfg["evaluate_erased"] or (out / "evaluation" / f"erased_{budget}" / "summary.json").exists():
            status("complete", manifest["steps"], manifest["distill_steps"])
            return

    # Reuse exact runtime and optimizer state on retry, with atomic manifest handoff.
    # The core-only milestone files separately support evaluation on a changed device layout.
    parent_replicas = jax_utils.replicate(parent)
    batch = cfg["num_envs"] // devices
    reset, train, opt = make_update(policy, cfg, env, batch)
    _, imitate, imitation_opt = make_update(policy, cfg, env, batch, distill=True)
    def fresh_stream(salt):
        return reset(jax.random.split(jax.random.fold_in(jax.random.PRNGKey(args.seed), salt), devices))

    if "restart" in manifest:
        # Resume a committed step; its evaluation can still be incomplete.
        teacher_steps, steps = manifest["distill_steps"], manifest["steps"]
        phase = manifest["phase"]
    else:
        teacher_steps = steps = 0
        phase = "teacher" if cfg["distill_steps"] else "ppo"
    stream = fresh_stream(2825 if phase == "teacher" else 2826)
    core_dev = jax_utils.replicate(core)
    opt_dev = jax_utils.replicate((imitation_opt if phase == "teacher" else opt).init(core))
    if "restart" in manifest:
        # Checkpoints have one host copy for parameters/Adam; streams retain the device axis.
        template = (core, jax_utils.unreplicate(opt_dev), jax.device_get(stream))
        restored = serialization.from_bytes(template, (out / manifest["restart"]).read_bytes())
        core = jax.tree_util.tree_map(jnp.asarray, restored[0])
        core_dev = jax_utils.replicate(core)
        opt_dev = jax_utils.replicate(jax.tree_util.tree_map(jnp.asarray, restored[1]))
        stream = jax.tree_util.tree_map(
            lambda x: jax.device_put_sharded(list(x), jax.local_devices()), restored[2])

    def commit(label):
        nonlocal manifest
        local_core = jax_utils.unreplicate(core_dev)
        save_core(label, local_core)
        previous = manifest.get("restart")
        # Use two alternating files. A crash before manifest replacement retains the previous state.
        name = "restart_b.msgpack" if previous == "restart_a.msgpack" else "restart_a.msgpack"
        record = (local_core, jax_utils.unreplicate(opt_dev), stream)
        write_atomic(out / name, serialization.to_bytes(jax.device_get(record)))
        manifest = dict(phase=phase, steps=steps, distill_steps=teacher_steps,
                        label=str(label), restart=name, stage="checkpoint", signature=signature)
        write_json(manifest_file, manifest)
        return local_core

    if not manifest:
        save_core("initial", core)
    if not (out / "evaluation/initial/summary.json").exists():
        status("evaluating initial transfer", steps, teacher_steps)
        assess(load_core("initial", core), "initial", 0, 0)

    def updates(fn, count, is_teacher=False):
        nonlocal core_dev, opt_dev, stream, steps, teacher_steps
        started = time.monotonic()
        initial_steps = teacher_steps if is_teacher else steps
        for update_number in range(count):
            core_dev, opt_dev, stream, metrics = fn(parent_replicas, core_dev, opt_dev, stream)
            if is_teacher:
                teacher_steps += n
            else:
                steps += n
            if update_number % cfg["log_every"] == 0 or update_number + 1 == count:
                values = np.asarray(jax.device_get(metrics[0]))
                if not np.isfinite(values).all():
                    raise FloatingPointError(f"Nonfinite losses: {values}")
                elapsed = time.monotonic() - started
                current = teacher_steps if is_teacher else steps
                status("distilling" if is_teacher else "training", steps, teacher_steps,
                       loss_metrics=list(map(float,values)), sps=(current-initial_steps)/elapsed)
    if phase == "teacher":
        updates(imitate, (cfg["distill_steps"] - teacher_steps) // n, is_teacher=True)
        # Restart Adam and use a fresh common simulator stream for online training for every arm.
        phase = "ppo"
        opt_dev = jax_utils.replicate(opt.init(jax_utils.unreplicate(core_dev)))
        stream = fresh_stream(2826)
        commit(0)
    elif not manifest:
        commit(0)

    milestones = sorted({0, *(int(x) for x in cfg["checkpoints"] if 0 < int(x) < budget), budget})
    for target in milestones:
        step = ((target + n - 1) // n) * n
        if steps < step:
            updates(train, (step-steps) // n)
            commit(target)
        elif not path_for(target).exists():
            if step != steps:
                raise RuntimeError(f"Missing historical checkpoint at {target}")
            commit(target)
        final = target == budget
        if not (out / "evaluation" / str(target) / "summary.json").exists():
            status("evaluating", steps, teacher_steps, milestone=target)
            restored = load_core(target, core)
            assess(restored, target, step, target, final=final)
    if cfg["evaluate_erased"] and not (out / "evaluation" / f"erased_{budget}" / "summary.json").exists():
        status("evaluating erased history", steps, teacher_steps)
        assess(load_core(budget, core), f"erased_{budget}", steps, budget, final=True, erased=True)
    manifest.update(stage="complete")
    write_json(manifest_file, manifest)
    status("complete", steps, teacher_steps)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--arm", choices=["gtrxl", "sru", "fresh_sru"], required=True)
    cli.add_argument("--seed", type=int, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--require-gpu", action="store_true")
    cli.add_argument("--evaluate", choices=["intact","erased"])
    cli.add_argument("--at-steps")
    run(cli.parse_args())


if __name__ == "__main__":
    main()
