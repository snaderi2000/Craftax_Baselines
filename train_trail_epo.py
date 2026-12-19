"""Evolutionary policy optimization on a pretrained Craftax Classic footprint SRU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from typing import NamedTuple

# Import the shared FrozenTrail bootstrap first: it selects the original trail trainer.
from experiments.trajectory_concepts_ppo import FrozenTrail, log_probability, write_atomic, write_json
from experiments.gtrxl_ppo import make_env
from craftax.craftax_classic.constants import Achievement
from flax import jax_utils, linen as nn, serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax
from sparse_resets import SparseResetBatch
from wrappers import AutoResetEnvWrapper


DEFAULTS = dict(num_envs=2048, num_steps=64, minibatches=8, update_epochs=4,
                learning_rate=3e-5, gamma=.99, gae_lambda=.8, clip_eps=.2,
                entropy_coef=.01, value_coef=.5, max_grad_norm=1., population_size=8,
                gene_dim=8, head_width=128, generation_updates=64, min_episodes=16,
                mutation_std=.15, elite_count=2, log_every=10, max_steps=500_000_000,
                checkpoints=[100_000_000], max_hours=None)


def settings(preset):
    return {**DEFAULTS, **preset.get("online", {})}


class ConditionalHead(nn.Module):
    width: int

    @nn.compact
    def __call__(self, features, genes):
        state = nn.LayerNorm(use_scale=False, use_bias=False)(features)
        state = jnp.tanh(nn.Dense(self.width, name="state")(state))
        common = nn.Dense(18, kernel_init=nn.initializers.zeros, name="common")(state)
        # A fixed zero master gene bypasses the conditional path exactly. All
        # followers share this state-dependent adapter and its small initial scale.
        code = nn.Dense(self.width, use_bias=False, name="code")(genes)
        conditional = nn.Dense(18, use_bias=False, kernel_init=nn.initializers.normal(.01),
                               name="conditional")(state * code)
        correction = common + conditional
        return correction[..., :17], correction[..., 17]


class EpoPolicy:
    def __init__(self, trail, cfg):
        self.trail = trail
        self.model = ConditionalHead(cfg["head_width"])
        self.gene_dim = cfg["gene_dim"]

    def init(self, key):
        width = self.trail.config["LAYER_SIZE"] + 22 + 63
        return self.model.init(key, jnp.zeros((1, width)), jnp.zeros((1, self.gene_dim)))["params"]

    def features(self, variables, hidden, obs, reset):
        hidden, distribution, value = self.trail.net.apply(variables, hidden, (obs[None], reset[None]))
        features = jnp.concatenate((hidden, obs[..., 1323:1345], obs[..., -63:]), axis=-1)
        return hidden, features, distribution.logits[0], value[0]

    def head(self, params, features, base_logits, base_value, gene):
        logits, value = self.model.apply({"params": params}, features, gene)
        return base_logits + logits, base_value + value


class Stream(NamedTuple):
    observation: object
    state: object
    hidden: object
    reset: object
    key: object
    gene: object
    version: object


class Row(NamedTuple):
    features: object
    base_logits: object
    base_value: object
    gene: object
    action: object
    logp: object
    value: object
    master_logp: object
    master_value: object
    reward: object
    done: object
    follower: object
    follower_kl: object
    eligible: object
    win: object


def targets(reward, done, value, bootstrap, capped_rho, gamma, lam):
    """Off-policy lambda return with V-trace coefficients; all rhos=1 gives usual GAE."""
    def step(carry, xs):
        next_value, next_correction = carry
        r, ended, v, rho = xs
        discount = gamma * (1. - ended)
        advantage = r + discount * next_value - v + discount * lam * next_correction
        correction = rho * advantage
        return (v, correction), (advantage, v + correction)
    _, out = jax.lax.scan(step, (bootstrap, jnp.zeros_like(bootstrap)),
                          (reward, done, value, capped_rho), reverse=True)
    return out


def make_train(policy, cfg, env, env_params, batch):
    population = cfg["population_size"]
    sparse = SparseResetBatch(AutoResetEnvWrapper(env), batch)
    reset_env = jax.vmap(env.reset, (0, None))
    ach_keys = tuple("Achievements/" + a.name.lower() for a in Achievement)
    optimizer = optax.chain(optax.clip_by_global_norm(cfg["max_grad_norm"]),
                            optax.adam(cfg["learning_rate"], eps=1.e-5))

    def reset(key):
        key, world = jax.random.split(key)
        obs, state = reset_env(jax.random.split(world, batch), env_params)
        return Stream(obs, state, policy.trail.zero_hidden(batch), jnp.ones(batch, bool),
                      key, jnp.zeros((batch, cfg["gene_dim"])), jnp.zeros(batch, jnp.int32))

    def update(params, opt_state, stream, variables, bank, generation):
        # Half of global lanes provide purely on-policy master experience.
        lane = jax.lax.axis_index("gpu") * batch + jnp.arange(batch)
        ids = jnp.where(lane % 2 == 0, 0, 1 + (lane // 2) % population)

        def observe(s):
            # New generations take effect only when a new episode starts.
            gene = jnp.where(s.reset[:, None], bank[ids], s.gene)
            version = jnp.where(s.reset, generation, s.version)
            h, features, base_logits, base_value = policy.features(
                variables, s.hidden, s.observation, s.reset)
            logits, value = policy.head(params, features, base_logits, base_value, gene)
            master_logits, master_value = policy.head(
                params, features, base_logits, base_value, jnp.zeros_like(gene))
            return gene, version, h, features, base_logits, base_value, logits, value, master_logits, master_value

        def tick(s, _):
            gene, version, h, f, bl, bv, logits, value, ml, mv = observe(s)
            key, actions, steps = jax.random.split(s.key, 3)
            a = jax.random.categorical(actions, logits)
            obs, state, reward, done, info = sparse.step_local(
                jax.random.split(steps, batch), s.state, a, env_params)
            win = jnp.all(jnp.stack([info[k] > 0 for k in ach_keys]), axis=0)
            eligible = done & (version == generation)
            follower_kl = jnp.sum(jax.nn.softmax(logits) * (jax.nn.log_softmax(logits)
                                    - jax.nn.log_softmax(ml)), axis=-1)
            row = Row(f, bl, bv, gene, a, log_probability(logits, a), value,
                      log_probability(ml, a), mv, reward, done, ids != 0, follower_kl, eligible, win)
            return Stream(obs, state, h, done, key, gene, version), row

        stream, rows = jax.lax.scan(tick, stream, None, length=cfg["num_steps"])
        _, _, _, _, _, _, _, boot, _, master_boot = observe(stream)
        rho = jnp.exp(jnp.minimum(rows.master_logp - rows.logp, 0.))
        own = targets(rows.reward, rows.done, rows.value, boot, jnp.ones_like(rho),
                      cfg["gamma"], cfg["gae_lambda"])
        master = targets(rows.reward, rows.done, rows.master_value, master_boot, rho,
                         cfg["gamma"], cfg["gae_lambda"])
        eps = cfg["clip_eps"]
        totals = jnp.stack([jnp.bincount(ids, weights=flag.sum(axis=0), length=population + 1)
                            for flag in (rows.eligible, rows.eligible & rows.win)])
        totals = jax.lax.psum(totals, "gpu")

        # Frozen recurrent features and behavior probabilities are factual. The only
        # optimized module is feedforward, so its minibatches can shuffle individual steps.
        n = cfg["num_steps"] * batch
        data = jax.tree_util.tree_map(lambda x: x.reshape((n,) + x.shape[2:]),
                                      (rows, own, master, rho))

        def epoch(carry, _):
            p, opt, key = carry
            key, shuffle = jax.random.split(key)
            batches = jax.random.permutation(shuffle, n).reshape(cfg["minibatches"], -1)

            def mini(carry, indices):
                p, opt = carry
                row, (adv, ret), (ma, mr), weight = jax.tree_util.tree_map(lambda x: x[indices], data)
                def loss(par):
                    def objective(gene, old_logp, old_value, advantage, value_target):
                        logits, value = policy.head(par, row.features, row.base_logits, row.base_value, gene)
                        logp = log_probability(logits, row.action)
                        ratio = jnp.exp(logp - old_logp)
                        a = (advantage - advantage.mean()) / (advantage.std() + 1.e-8)
                        actor = -jnp.minimum(ratio * a, jnp.clip(ratio, 1-eps, 1+eps) * a)
                        clipped = old_value + jnp.clip(value - old_value, -eps, eps)
                        critic = .5 * jnp.maximum((value-value_target)**2, (clipped-value_target)**2)
                        entropy = -jnp.sum(jax.nn.softmax(logits) * jax.nn.log_softmax(logits), axis=-1)
                        return actor, critic, entropy
                    actor, critic, entropy = objective(row.gene, row.logp, row.value, adv, ret)
                    ma_loss, mv_loss, _ = objective(jnp.zeros_like(row.gene), row.master_logp,
                                                    row.master_value, ma, mr)
                    # Clipped likelihood against the *old master* controls its update,
                    # while fixed master/behavior ratios correct follower samples.
                    mask = row.follower.astype(jnp.float32)
                    cross = (mask * (weight * ma_loss + cfg["value_coef"] * mv_loss)).mean()
                    total = (actor + cfg["value_coef"] * critic - cfg["entropy_coef"] * entropy).mean() + cross
                    return total, jnp.stack((total, actor.mean(), critic.mean(), entropy.mean(),
                                             cross, weight.mean(), (mask * row.follower_kl).sum()
                                             / jnp.maximum(mask.sum(), 1)))
                (_, metrics), grad = jax.value_and_grad(loss, has_aux=True)(p)
                grad = jax.lax.pmean(grad, "gpu")
                updates, opt = optimizer.update(grad, opt, p)
                return (optax.apply_updates(p, updates), opt), metrics

            (p, opt), stats = jax.lax.scan(mini, (p, opt), batches)
            return (p, opt, key), stats.mean(0)

        (params, opt_state, _), stats = jax.lax.scan(
            epoch, (params, opt_state, jax.random.fold_in(stream.key, 943)), None,
            length=cfg["update_epochs"])
        return params, opt_state, stream, totals, jax.lax.pmean(stats.mean(0), "gpu")

    return jax.pmap(reset), jax.pmap(update, axis_name="gpu", in_axes=(0,0,0,0,None,None),
                                     donate_argnums=(0,1,2)), optimizer


def new_bank(seed, cfg):
    rng = np.random.default_rng(seed)
    bank = rng.uniform(-1., 1., (cfg["population_size"]+1, cfg["gene_dim"])).astype(np.float32)
    bank[0] = 0.
    return bank


def evolve(bank, totals, cfg, seed, generation):
    """Keep elite follower genes unchanged; crossover then perturb remaining slots."""
    episodes, wins = totals[:, 1:]
    if np.any(episodes < cfg["min_episodes"]):
        raise ValueError("Incomplete generation")
    rng = np.random.default_rng(np.random.SeedSequence([seed, generation, 14891]))
    # Randomized ties avoid repeatedly favoring low-index slots on a saturated task.
    rank = 1 + np.lexsort((rng.uniform(size=len(episodes)), -wins / episodes))
    elites = rank[:cfg["elite_count"]]
    result = bank.copy()
    for slot in rank[len(elites):]:
        first, second = rng.choice(elites, size=2, replace=False)
        child = np.where(rng.integers(2, size=bank.shape[1]), bank[first], bank[second])
        child += rng.normal(0., cfg["mutation_std"], size=child.shape).astype(np.float32)
        result[slot] = np.clip(child, -1., 1.)
    return result, elites.tolist()


def validate(cfg, devices):
    for key in ("num_envs","num_steps","minibatches","update_epochs","population_size","gene_dim",
                "head_width","generation_updates","min_episodes","log_every","max_steps","elite_count"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if cfg["num_envs"] % devices or cfg["num_envs"] % (2*cfg["population_size"]):
        raise ValueError("Need complete GPU shards and evenly allocated follower lanes")
    if cfg["num_envs"]//devices * cfg["num_steps"] % cfg["minibatches"]:
        raise ValueError("Incomplete local minibatches")
    if not 2 <= cfg["elite_count"] < cfg["population_size"]:
        raise ValueError("Require at least two elites and one child slot")
    if not 0 < cfg["clip_eps"] < 1 or not 0 < cfg["gamma"] <= 1 or not 0 <= cfg["gae_lambda"] <= 1:
        raise ValueError("Invalid PPO clipping or return horizon")
    for key in ("learning_rate", "max_grad_norm", "mutation_std"):
        if not np.isfinite(cfg[key]) or cfg[key] <= 0:
            raise ValueError(f"{key} must be positive")


def train(args):
    preset = json.loads(args.config.read_text())
    cfg = settings(preset)
    devices = jax.local_device_count()
    seed = int(preset["seed"])
    if args.require_gpu and jax.default_backend() != "gpu":
        raise RuntimeError("GPU requested")
    if args.require_gpu and "gpus" in preset and len(preset["gpus"]) != devices:
        raise ValueError("Visible devices differ from the preset")
    if args.smoke:
        nenv = math.lcm(8, devices)
        cfg.update(num_envs=nenv, num_steps=2, update_epochs=1, minibatches=1, max_steps=4*nenv,
                   checkpoints=[2*nenv], population_size=4, elite_count=2,
                   min_episodes=1, generation_updates=1, log_every=1)
    validate(cfg, devices)
    out = args.out.resolve()
    (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    cpath, parent = (Path(preset[k]).resolve() for k in ("parent_config","parent_checkpoint"))
    sig_data = dict(parent_checkpoint=str(parent), parent_config=str(cpath), settings=cfg,
                    devices=devices, seed=seed, smoke=args.smoke)
    signature = hashlib.sha256(json.dumps(sig_data,sort_keys=True).encode()).hexdigest()
    configuration = out / "configuration.json"
    if configuration.exists() and json.loads(configuration.read_text())["signature"] != signature:
        raise ValueError("Existing configuration differs")
    write_json(configuration, {**sig_data, "signature":signature})
    manifest = out / "latest.json"
    saved = json.loads(manifest.read_text()) if manifest.exists() else {}
    if saved and saved.get("signature") != signature:
        raise ValueError("Checkpoint manifest configuration differs")
    if saved.get("stage") == "complete":
        return
    started = time.time()
    deadline = args.deadline
    if cfg["max_hours"] is not None:
        deadline = min(deadline, saved.get("started", started) + 3600*cfg["max_hours"])
    def progress(stage, steps, **extra):
        info = dict(stage=stage,steps=steps,step_target=cfg["max_steps"],updated=time.time(),**extra)
        write_json(out / "progress.json", info)
        print(json.dumps(info,allow_nan=False),flush=True)

    trail = FrozenTrail(cpath)
    variables = trail.load(parent)
    if not (trail.config.get("SRU_RESIDUAL_ACTOR_CRITIC") and trail.config.get("DEATH_PENALTY",0)==0
            and not trail.config.get("PREWIN_NONLAVA_PENALTY") and not trail.config.get("ALL22_TERMINAL_BONUS")):
        raise ValueError("Expected trail SRU with standard lava-only objective")
    env = make_env(trail.config)
    env_params = env.default_params
    if args.smoke:
        env_params = env_params.replace(max_timesteps=2)
    policy = EpoPolicy(trail, cfg)
    key, init_key = jax.random.split(jax.random.PRNGKey(seed))
    params = policy.init(init_key)
    reset, update, optimizer = make_train(policy, cfg, env, env_params, cfg["num_envs"]//devices)
    bank = new_bank(seed, cfg)
    totals = np.zeros((2, len(bank)), np.int64)
    generation = 0
    age = 0
    steps = 0
    stream = reset(jax.random.split(key, devices))
    opt_state = optimizer.init(params)
    if saved:
        template = (params, opt_state, jax.device_get(stream), bank, totals)
        params, opt_state, sharded, bank, totals = serialization.from_bytes(
            template, (out / saved["restart"]).read_bytes())
        stream = jax.tree_util.tree_map(lambda x: jax.device_put_sharded(list(x), jax.local_devices()), sharded)
        # msgpack arrays may be read-only; score accumulation needs owned storage.
        totals = np.array(totals, copy=True)
        generation, age, steps = (saved[k] for k in ("generation","generation_updates","steps"))
    variables_dev = jax_utils.replicate(variables)
    params_dev = jax_utils.replicate(params)
    opt_dev = jax_utils.replicate(opt_state)
    batch_size = cfg["num_envs"]*cfg["num_steps"]
    def commit(label, stage="checkpoint"):
        nonlocal saved
        local = jax.device_get(jax_utils.unreplicate(params_dev))
        master = f"checkpoints/master_{label}.msgpack"
        write_atomic(out / master, serialization.to_bytes(local))
        restart = "restart_b.msgpack" if saved.get("restart")=="restart_a.msgpack" else "restart_a.msgpack"
        record = local, jax_utils.unreplicate(opt_dev), stream, bank, totals
        write_atomic(out / restart, serialization.to_bytes(jax.device_get(record)))
        saved = dict(stage=stage, steps=steps, label=int(label), master=master, restart=restart,
                     generation=generation, generation_updates=age, signature=signature,
                     started=saved.get("started",started))
        write_json(manifest, saved)

    if not saved:
        first = jax.device_get(jax.tree_util.tree_map(lambda x: x[0,:1], stream))
        _, features, logits, value = policy.features(variables, first.hidden, first.observation, first.reset)
        zero = jnp.zeros((1,cfg["gene_dim"]))
        ours, v = policy.head(params, features, logits, value, zero)
        if not np.array_equal(ours, logits) or not np.array_equal(v,value):
            raise RuntimeError("Initial master differs from parent")
        write_json(out/"transfer.json",dict(action_logits_max_abs=0.,value_max_abs=0.,
                   trainable_parameters=sum(x.size for x in jax.tree_util.tree_leaves(params)),
                   frozen_parameters=sum(x.size for x in jax.tree_util.tree_leaves(variables))))
        commit(0)

    milestones = sorted({int(x) for x in cfg["checkpoints"] if 0 < x < cfg["max_steps"]} | {cfg["max_steps"]})
    if args.stop_at is not None:
        if args.stop_at not in milestones:
            raise ValueError("--stop-at must be one of the scheduled checkpoints")
        milestones = [x for x in milestones if x <= args.stop_at]
    base_steps = steps
    training_started = time.monotonic()
    for target in milestones:
        if steps >= target:
            continue
        while steps < target and time.time() < deadline:
            params_dev, opt_dev, stream, counts, metrics = update(
                params_dev, opt_dev, stream, variables_dev, bank, np.int32(generation))
            totals += np.asarray(counts[0], dtype=np.int64)
            steps += batch_size
            age += 1
            if age >= cfg["generation_updates"] and np.all(totals[0,1:] >= cfg["min_episodes"]):
                bank, elites = evolve(bank, totals, cfg, seed, generation)
                write_json(out / f"generation_{generation:05d}.json",
                           dict(generation=generation, steps=steps, elites=elites,
                                episodes=totals[0].tolist(), wins=totals[1].tolist(),
                                next_codes=bank.tolist()))
                generation += 1
                age = 0
                totals.fill(0)
            if (steps//batch_size) % cfg["log_every"] == 0 or steps >= target:
                metric_values = np.asarray(metrics[0])
                if not np.isfinite(metric_values).all():
                    raise FloatingPointError(f"Nonfinite EPO loss metrics: {metric_values}")
                progress("training",steps,generation=generation,loss_metrics=metric_values.tolist(),
                         metric_names=["total","actor","critic","entropy","master_follower_loss",
                                       "mean_capped_importance_ratio","follower_master_kl"],
                         sps=(steps-base_steps)/(time.monotonic()-training_started))
        reached = steps >= target
        done = not reached or target == cfg["max_steps"]
        commit(target if reached else steps, "complete" if done else "checkpoint")
        if done:
            progress("complete",steps,generation=generation,reason="step limit" if reached else "wall clock")
            return
    progress("checkpoint", steps, generation=generation, reason="requested milestone")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--require-gpu",action="store_true")
    cli.add_argument("--deadline",type=float,default=float("inf"))
    cli.add_argument("--stop-at", type=int)
    train(cli.parse_args())


if __name__ == "__main__":
    main()
