"""End-to-end recurrent evolutionary PPO and its matched plain-PPO control on Classic."""
import argparse
import hashlib
import json
import math
from collections import deque
from pathlib import Path
import time
from typing import NamedTuple

# Bootstrap the exact motion/trail wrappers and packed recurrent cell used by trail PPO.
from train_trail_epo import DEFAULTS, evolve, new_bank, targets
from experiments.trajectory_concepts_ppo import log_probability, write_atomic, write_json
from ppo_rnn_og import ScannedRNN
from fused_sru import run_sru
from sparse_resets import SparseResetBatch
from symbolic_motion_inputs import with_motion_inputs
from wrappers import AutoResetEnvWrapper, ClassicDeathPenaltyWrapper, ClassicLavaPenaltyWrapper
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import Achievement
from flax import jax_utils, linen as nn, serialization
import jax
import jax.numpy as jnp
import numpy as np
import optax


def fresh_settings(preset):
    return {**DEFAULTS, "width": 256, "gene_dim": 16, "conditioning_scale": .35,
            "fitness_bonus": 22., "learning_rate": 2e-4, "learning_rate_final_fraction": .15,
            "death_penalty": 0., "lava_penalty": 2., **preset["online"]}


def make_environment(cfg, *, shaped=True):
    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
    if shaped and cfg["death_penalty"]:
        env = ClassicDeathPenaltyWrapper(env, cfg["death_penalty"])
    if shaped and cfg["lava_penalty"]:
        env = ClassicLavaPenaltyWrapper(env, cfg["lava_penalty"])
    return with_motion_inputs(env, {"MOTION_INPUTS": True, "SYMBOLIC_ENCODER": "mlp",
                                    "SRU_FADING_TRAIL": "trail"})


class FreshPolicy(nn.Module):
    """Genes modulate decisions after memory, so replaying a follower history under master is exact."""
    width: int
    gene_dim: int
    conditioning_scale: float

    def setup(self):
        self.encoder = nn.Dense(self.width, kernel_init=nn.initializers.orthogonal(np.sqrt(2)))
        self.memory = ScannedRNN(spatial_gate=True)
        self.actor = nn.Dense(self.width)
        self.value = nn.Dense(self.width)
        self.logits = nn.Dense(17, kernel_init=nn.initializers.orthogonal(.01))
        self.critic = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.))
        self.code = nn.Dense(self.width, use_bias=False)
        self.code_readout = nn.Dense(18, use_bias=False)
        self.code_bias = nn.Dense(18, use_bias=False)

    def both(self, hidden, obs, reset, genes, *, followers=True):
        encoding = nn.relu(self.encoder(obs))
        if self.is_initializing():
            hidden, memory = self.memory(hidden, (encoding, reset))
        else:
            hidden, memory = run_sru(self.variables["params"]["memory"], hidden, encoding, reset)
        features = jnp.concatenate((encoding, memory), axis=-1)
        actor_features = nn.relu(self.actor(features))
        master = self.logits(actor_features)
        master_value = self.critic(nn.relu(self.value(features)))[..., 0]
        if not followers:
            return hidden, master, master_value, master, master_value
        # Zero is exactly the master. A nonzero gene can change both action priors and
        # their state dependence, even in the first exploration rollout.
        conditioned = self.code(genes) * (1. + jnp.tanh(actor_features))
        delta = self.conditioning_scale * (self.code_bias(genes) + self.code_readout(conditioned))
        return hidden, master + delta[..., :17], master_value + delta[..., 17], master, master_value

    def __call__(self, hidden, obs, resets, genes):
        return self.both(hidden, obs, resets, genes)[:3]


class ObservationGenePolicy(nn.Module):
    """Shared Craftax policy with the released EPO embedding lookup before memory."""
    width: int
    gene_dim: int
    agents: int

    def setup(self):
        self.embeddings = self.param("embeddings", nn.initializers.normal(1.), (self.agents, self.gene_dim))
        self.encoder = nn.Dense(self.width, kernel_init=nn.initializers.orthogonal(np.sqrt(2)))
        self.memory = ScannedRNN(spatial_gate=True)
        self.actor = nn.Dense(self.width)
        self.value = nn.Dense(self.width)
        self.logits = nn.Dense(17, kernel_init=nn.initializers.orthogonal(.01))
        self.critic = nn.Dense(1, kernel_init=nn.initializers.orthogonal(1.))

    def indexed(self, hidden, obs, reset, ids):
        return self(hidden, obs, reset, self.embeddings[ids])

    def __call__(self, hidden, obs, reset, genes):
        encoding = nn.relu(self.encoder(jnp.concatenate((obs, genes), axis=-1)))
        if self.is_initializing():
            hidden, memory = self.memory(hidden, (encoding, reset))
        else:
            hidden, memory = run_sru(self.variables["params"]["memory"], hidden, encoding, reset)
        features = jnp.concatenate((encoding, memory), axis=-1)
        return hidden, self.logits(nn.relu(self.actor(features))), self.critic(nn.relu(self.value(features)))[..., 0]


def fresh_policy(cfg):
    if cfg.get("observation_gene"):
        return ObservationGenePolicy(cfg["width"], cfg["gene_dim"], cfg["population_size"] + 1)
    return FreshPolicy(cfg["width"], cfg["gene_dim"], cfg["conditioning_scale"])


class Stream(NamedTuple):
    obs: object
    world: object
    hidden: object
    reset: object
    key: object
    gene: object
    version: object
    cohort: object


class ObservationStream(NamedTuple):
    obs: object
    world: object
    hidden: object
    reset: object
    key: object
    gene: object
    version: object
    cohort: object
    master_hidden: object
    latest_score: object


class Row(NamedTuple):
    obs: object
    reset: object
    gene: object
    action: object
    logp: object
    value: object
    master_logp: object
    master_value: object
    reward: object
    done: object
    kl: object
    scored: object
    achievements: object


def episode_code(reset, old_gene, old_version, old_cohort, bank_row, generation):
    # Exactly one score per physical follower lane, the first episode begun in this generation.
    return (jnp.where(reset[:, None], bank_row, old_gene),
            jnp.where(reset, generation, old_version),
            jnp.where(reset, old_version != generation, old_cohort))


def score_bank(totals, cfg):
    return (totals[2] + cfg["fitness_bonus"] * totals[1]) / np.maximum(1, totals[0])


def select_bank(bank, totals, cfg, seed, generation):
    # evolve() sorts row 1 / row 0. Pass an unsaturated graded score, preserving its
    # crossover, tie randomness, unmodified elites and zero master code.
    combined = totals[2] + cfg["fitness_bonus"] * totals[1]
    return evolve(bank, np.stack((totals[0], combined)), cfg, seed, generation)


def replace_worst(embeddings, fitness):
    # The release keeps the deployment agent's slot fixed and replaces one row.
    order = sorted(range(1, len(embeddings)), key=lambda i: (fitness[i], i), reverse=True)
    updated = embeddings.copy()
    parents, worst = order[:2], order[-1]
    updated[worst] = embeddings[parents].mean(axis=0)
    return updated, parents, worst


def make_train(model, cfg, env, batch, evolutionary):
    replicas = jax.local_device_count()
    horizon = cfg["num_steps"]
    population = cfg["population_size"]
    local_lanes = jnp.arange(batch)
    keys = tuple("Achievements/" + a.name.lower() for a in Achievement)
    sparse = SparseResetBatch(AutoResetEnvWrapper(env), batch)
    env_params = env.default_params
    reset_env = jax.vmap(env.reset, in_axes=(0, None))
    n_grads = (math.ceil(cfg["max_steps"] / (replicas * batch * horizon))
               * cfg["update_epochs"] * cfg["minibatches"])
    lr = optax.linear_schedule(cfg["learning_rate"], cfg["learning_rate"] * cfg["learning_rate_final_fraction"], n_grads)
    optimizer = optax.chain(optax.clip_by_global_norm(cfg["max_grad_norm"]), optax.adam(lr, eps=1.e-5))
    eps = cfg["clip_eps"]
    input_genes = cfg.get("observation_gene", False)

    def reset(key):
        key, world = jax.random.split(key)
        obs, state = reset_env(jax.random.split(world, batch), env_params)
        hidden = jnp.zeros((batch, model.width))
        stream = Stream(obs, state, hidden, jnp.ones(batch, bool), key,
                        jnp.zeros((batch, model.gene_dim)), jnp.full(batch, -1, jnp.int32), jnp.zeros(batch, bool))
        if input_genes:
            return ObservationStream(*stream, hidden, jnp.full((batch,), -1, jnp.int32))
        return stream

    def update(params, opt_state, stream, bank, generation):
        lanes = jax.lax.axis_index("gpu") * batch + local_lanes
        ids = lanes % (population + 1) if input_genes else jnp.where(lanes % 2 == 0, 0, 1 + (lanes // 2) % population)
        if not evolutionary:
            ids = jnp.zeros_like(ids)
        start_hidden = stream.hidden
        if input_genes:
            start_master_hidden = stream.master_hidden
            shadow = jax.random.randint(jax.random.fold_in(stream.key, 148), (), 1, population + 1)
            shadow = jax.lax.psum(jnp.where(jax.lax.axis_index("gpu") == 0, shadow, 0), "gpu")

        def forward(p, hidden, obs, resets, agent_ids):
            return model.apply({"params": p}, hidden, obs, resets, agent_ids, method=model.indexed)

        def observe(s):
            if input_genes:
                h, l, v = forward(params, s.hidden, s.obs[None], s.reset[None], ids[None])
                if evolutionary:
                    mh, ml, mv = forward(params, s.master_hidden, s.obs[None], s.reset[None], jnp.zeros_like(ids[None]))
                else:
                    mh, ml, mv = h, l, v
                return ids, s.version, s.cohort, h, l[0], v[0], ml[0], mv[0], mh
            gene, version, cohort = episode_code(s.reset, s.gene, s.version, s.cohort, bank[ids], generation)
            h, l, v, ml, mv = model.apply({"params": params}, s.hidden, s.obs[None], s.reset[None], gene[None],
                                         followers=evolutionary, method=model.both)
            return gene, version, cohort, h, l[0], v[0], ml[0], mv[0], h

        def tick(s, _):
            gene, version, cohort, h, logits, value, ml, mv, mh = observe(s)
            key, action_key, world_key = jax.random.split(s.key, 3)
            action = jax.random.categorical(action_key, logits)
            obs, world, reward, done, info = sparse.step_local(jax.random.split(world_key, batch),
                                                                 s.world, action, env_params)
            achievements = sum((info[k] > 0).astype(jnp.int32) for k in keys)
            kl = jnp.sum(jax.nn.softmax(logits) * (jax.nn.log_softmax(logits) - jax.nn.log_softmax(ml)), axis=-1)
            scored = done if input_genes else done & cohort & (version == generation)
            row = Row(s.obs, s.reset, gene, action, log_probability(logits, action), value,
                      log_probability(ml, action), mv, reward, done, kl, scored, achievements)
            if input_genes:
                latest_score = jnp.where(done, achievements, s.latest_score)
                return s._replace(obs=obs, world=world, hidden=h, reset=done, key=key,
                                  master_hidden=mh, latest_score=latest_score), row
            return Stream(obs, world, h, done, key, gene, version, cohort), row

        stream, rows = jax.lax.scan(tick, stream, None, length=horizon)
        _, _, _, _, _, boot, _, master_boot, _ = observe(stream)
        rho = jnp.exp(jnp.minimum(0., rows.master_logp - rows.logp))
        own = targets(rows.reward, rows.done, rows.value, boot, jnp.ones_like(rho), cfg["gamma"], cfg["gae_lambda"])
        if input_genes:
            # The release relabels one follower block with the leader ID and uses a TD(0) target.
            next_value = jnp.concatenate((rows.master_value[1:], master_boot[None]), axis=0)
            target = rows.reward + cfg["gamma"] * (~rows.done) * next_value
            master = (target - rows.master_value, target)
        else:
            master = targets(rows.reward, rows.done, rows.master_value, master_boot, rho, cfg["gamma"], cfg["gae_lambda"])
        stats_by_gene = jnp.stack([jnp.bincount(ids, weights=x.sum(axis=0), length=population+1)
            for x in (rows.scored, rows.scored & (rows.achievements == len(keys)),
                      rows.scored * rows.achievements, rows.done, rows.done & (rows.achievements == len(keys)),
                      rows.achievements, rows.reward)])
        if input_genes:
            known = stream.latest_score >= 0
            latest = jnp.stack((jnp.bincount(ids, weights=known.astype(jnp.int32), length=population+1),
                                jnp.bincount(ids, weights=jnp.maximum(stream.latest_score, 0), length=population+1)))
            stats_by_gene = jnp.concatenate((stats_by_gene, latest))
        stats_by_gene = jax.lax.psum(stats_by_gene, "gpu")

        def epoch(carry, _):
            p, opt, key = carry
            key, perm = jax.random.split(key)
            batches = jax.random.permutation(perm, batch).reshape(cfg["minibatches"], -1)

            def mini(carry, indices):
                p, opt = carry
                row, (adv, ret), (ma, mr), weight = jax.tree_util.tree_map(lambda a: a[:, indices],
                                                                             (rows, own, master, rho))
                follower = (ids[indices] != 0)[None]

                def objective(logits, value, old_logp, old_value, advantage, target):
                    logp = log_probability(logits, row.action)
                    ratio = jnp.exp(logp - old_logp)
                    # Normalize over the global minibatch as in a single-device PPO learner.
                    m, sq = jax.lax.pmean((advantage.mean(), jnp.square(advantage).mean()), "gpu")
                    a = (advantage - m) / jnp.sqrt(jnp.maximum(sq-m*m, 0.) + 1e-8)
                    actor = -jnp.minimum(ratio*a, jnp.clip(ratio, 1-eps, 1+eps)*a)
                    clipped = old_value + jnp.clip(value - old_value, -eps, eps)
                    value_loss = .5 * jnp.maximum((value-target)**2, (clipped-target)**2)
                    entropy = -jnp.sum(jax.nn.softmax(logits) * jax.nn.log_softmax(logits), axis=-1)
                    return actor, value_loss, entropy

                def loss(p):
                    if input_genes:
                        _, logits, v = forward(p, start_hidden[indices], row.obs, row.reset, row.gene)
                    else:
                        _, logits, v, ml, mv = model.apply({"params": p}, start_hidden[indices], row.obs,
                            row.reset, row.gene, followers=evolutionary, method=model.both)
                    actor, critic, entropy = objective(logits, v, row.logp, row.value, adv, ret)
                    native = (actor + cfg["value_coef"]*critic - cfg["entropy_coef"]*entropy).mean()
                    cross = jnp.asarray(0., native.dtype)
                    if evolutionary and input_genes:
                        _, ml, mv = forward(p, start_master_hidden[indices], row.obs, row.reset, jnp.zeros_like(row.gene))
                        a, c, e = objective(ml, mv, row.logp, row.master_value, ma, mr)
                        cross = ((row.gene == shadow) * (a + cfg["value_coef"]*c - cfg["entropy_coef"]*e)).mean()
                    elif evolutionary:
                        a, c, _ = objective(ml, mv, row.master_logp, row.master_value, ma, mr)
                        cross = (follower * (weight*a + cfg["value_coef"]*c)).mean()
                    # Half the lanes have a second (importance-corrected) target for the master.
                    # Average by the number of training terms to keep first-order gradient scale matched.
                    scale = (1. + 1. / (population + 1) if input_genes else 1.5) if evolutionary else 1.
                    total = (native + cross) / scale
                    return total, jnp.stack((total, actor.mean(), critic.mean(), entropy.mean(), cross,
                                              weight.mean(), (follower * row.kl).mean()*2.))

                (_, stats), grads = jax.value_and_grad(loss, has_aux=True)(p)
                grads = jax.lax.pmean(grads, "gpu")
                updates, opt = optimizer.update(grads, opt, p)
                return (optax.apply_updates(p, updates), opt), stats
            (p, opt), stats = jax.lax.scan(mini, (p, opt), batches)
            return (p, opt, key), stats.mean(axis=0)
        (params, opt_state, _), stats = jax.lax.scan(epoch, (params, opt_state, jax.random.fold_in(stream.key, 943)),
                                                     None, length=cfg["update_epochs"])
        return params, opt_state, stream, stats_by_gene, jax.lax.pmean(stats.mean(axis=0), "gpu")

    return jax.pmap(reset), jax.pmap(update, axis_name="gpu", in_axes=(0, 0, 0, None, None),
                                      donate_argnums=(0, 1, 2)), optimizer


METRICS = ("loss", "actor_loss", "value_loss", "entropy", "master_follower_loss",
           "mean_capped_importance_ratio", "follower_master_kl")


def validate_settings(cfg, devices):
    from train_trail_epo import validate
    if cfg.get("observation_gene"):
        agents = cfg["population_size"] + 1
        for key in ("evolution_interval_steps", "evolution_warmup_steps"):
            if type(cfg[key]) is not int or cfg[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if cfg["num_envs"] % (devices * agents):
            raise ValueError("Every GPU must have equal lanes for all agents")
    else:
        validate(cfg, devices)
    if cfg["num_envs"] // devices % cfg["minibatches"]:
        raise ValueError("Recurrent minibatches must contain complete environment histories on every device")
    if cfg["min_episodes"] > cfg["num_envs"] // (2*cfg["population_size"]):
        raise ValueError("The required episodes exceed the balanced per-generation cohort")
    if cfg["death_penalty"] and cfg["lava_penalty"]:
        raise ValueError("Use one death cost")
    if (not 0 < cfg["learning_rate_final_fraction"] <= 1 or cfg["conditioning_scale"] <= 0
            or cfg["fitness_bonus"] < 0 or cfg["width"] < 1):
        raise ValueError("Invalid network, learning rate or population settings")


def train(args):
    preset = json.loads(args.config.read_text())
    cfg = fresh_settings(preset)
    devices = jax.local_device_count()
    if args.require_gpu and (jax.default_backend() != "gpu" or len(preset["arms"][args.arm]) != devices):
        raise RuntimeError("Requested GPU count differs from the visible GPU backend")
    validate_settings(cfg, devices)
    seed = int(preset["seed"])
    evolutionary = args.arm == "epo"
    batch_steps = cfg["num_envs"] * cfg["num_steps"]
    target = 32*batch_steps if args.smoke else cfg["max_steps"]
    if args.smoke and cfg.get("observation_gene"):
        cfg.update(evolution_interval_steps=8*batch_steps, evolution_warmup_steps=8*batch_steps)
    milestones = ({16*batch_steps, target} if args.smoke else
                  {int(t) for t in cfg["checkpoints"] if 0 < t < target} | {target})
    if args.stop_at is not None and args.stop_at not in milestones:
        raise ValueError("--stop-at must be a scheduled milestone")
    segment_end = args.stop_at or target
    out = args.out.resolve()
    (out/"checkpoints").mkdir(parents=True, exist_ok=True)
    config = dict(settings=cfg, arm=args.arm, seed=seed, devices=devices, smoke=args.smoke,
                  recipe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    signature = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    configuration = out/"configuration.json"
    if configuration.exists() and json.loads(configuration.read_text())["signature"] != signature:
        raise RuntimeError(f"Configuration changed at {out}")
    write_json(configuration, {**config, "signature": signature})
    manifest_path = out/"latest.json"
    saved = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    if saved and saved["signature"] != signature:
        raise RuntimeError("Checkpoint belongs to a different training configuration")
    if saved and saved["steps"] >= segment_end:
        return
    env = make_environment(cfg)
    obs_dim = env.observation_space(env.default_params).shape[0]
    input_genes = cfg.get("observation_gene", False)
    policy = fresh_policy(cfg)
    key, init = jax.random.split(jax.random.PRNGKey(seed))
    params = policy.init(init, jnp.zeros((1, cfg["width"])), jnp.zeros((1, 1, obs_dim)),
                         jnp.ones((1, 1), bool), jnp.zeros((1, 1, cfg["gene_dim"])))["params"]
    reset, update, optimizer = make_train(policy, cfg, env, cfg["num_envs"]//devices, evolutionary)
    stream = reset(jax.random.split(key, devices))
    opt_state = optimizer.init(params)
    bank = np.array(params["embeddings"]) if input_genes else new_bank(seed, cfg)
    if not evolutionary and not input_genes:
        bank.fill(0.)
    totals = np.zeros((3, len(bank)), dtype=np.int64)
    best_fitness = np.full(len(bank), -1.)
    last_selection_interval = 0
    steps = generation = age = 0
    if saved:
        template = (params, opt_state, jax.device_get(stream), bank, totals)
        params, opt_state, data, bank, totals = serialization.from_bytes(template, (out/saved["restart"]).read_bytes())
        stream = jax.tree_util.tree_map(lambda a: jax.device_put_sharded(list(a), jax.local_devices()), data)
        totals = np.array(totals, copy=True)
        steps, generation, age = (saved[k] for k in ("steps", "generation", "generation_updates"))
        if input_genes:
            best_fitness = np.array(saved["best_fitness"])
            last_selection_interval = saved["last_selection_interval"]
    params = jax_utils.replicate(params)
    opt_state = jax_utils.replicate(opt_state)
    run_start = time.time()
    segment_start_steps = steps
    updates_done = 0
    warmed_durations = deque(maxlen=24 if args.smoke else 64)
    smoke_timings = []
    last = {}
    log_counts = np.zeros((4, len(bank)), np.float64)
    slots = cfg["num_envs"] // (2*cfg["population_size"])

    def progress(stage, **extra):
        info = dict(stage=stage, arm=args.arm, updated=time.time(), steps=steps, step_target=target,
                    generation=generation, generation_updates=age, **last, **extra)
        write_json(out/"progress.json", info)
        print(json.dumps(info, allow_nan=False), flush=True)

    def save(label, stage):
        nonlocal saved
        weights = jax.device_get(jax_utils.unreplicate(params))
        encoded = serialization.to_bytes(weights)
        master = f"checkpoints/master_{int(label)}.msgpack"
        write_atomic(out/master, encoded)
        sidecar = dict(arm=args.arm, steps=steps, label=int(label), sha256=hashlib.sha256(encoded).hexdigest(),
                       master=master, generation=generation, gene_dim=cfg["gene_dim"], signature=signature)
        write_json((out/master).with_suffix(".json"), sidecar)
        restart = "restart_b.msgpack" if saved.get("restart") == "restart_a.msgpack" else "restart_a.msgpack"
        state = (weights, jax_utils.unreplicate(opt_state), stream, bank, totals)
        write_atomic(out/restart, serialization.to_bytes(jax.device_get(state)))
        saved = dict(**sidecar, restart=restart, generation_updates=age, stage=stage,
                     started=saved.get("started", run_start), warm_sps=last.get("warm_sps"))
        if input_genes:
            saved.update(best_fitness=best_fitness.tolist(), last_selection_interval=last_selection_interval)
        write_json(manifest_path, saved)

    if not saved:
        write_json(out/"founder.json", dict(arm=args.arm, seed=seed, codes=bank.tolist()))
        write_json(out/"initialization.json", dict(fresh=True, total_parameters=sum(
            int(a.size) for a in jax.tree_util.tree_leaves(jax_utils.unreplicate(params))), observation_size=obs_dim,
            hidden_width=cfg["width"], life_limit=env.default_params.max_timesteps,
            evolution=("best latest-episode mean per agent since last replacement" if input_genes else
                       "same complete first-episode cohort for every follower") if evolutionary else "none"))
        save(0, "initialized")
    progress("training")
    for label in sorted(t for t in milestones if t <= segment_end):
        if steps >= label:
            continue
        while steps < label and time.time() < args.deadline:
            before = time.monotonic()
            params, opt_state, stream, device_totals, stats = update(params, opt_state, stream, bank, np.int32(generation))
            counts, metrics = jax.device_get((device_totals[0], stats[0]))
            duration = time.monotonic()-before
            if not np.isfinite(metrics).all() or not np.isfinite(counts).all():
                raise FloatingPointError(f"Nonfinite learner metrics at step {steps}")
            steps += batch_steps
            age += 1
            updates_done += 1
            if args.smoke:
                smoke_timings.append(duration)
            if updates_done > 8:
                warmed_durations.append(duration)
            totals += counts[:3].astype(np.int64)
            log_counts += counts[3:7]
            if evolutionary and input_genes:
                interval = steps // cfg["evolution_interval_steps"]
                lanes_per_agent = cfg["num_envs"] // len(bank)
                if np.all(counts[7] == lanes_per_agent):
                    best_fitness = np.maximum(best_fitness, counts[8] / lanes_per_agent)
                    if steps >= cfg["evolution_warmup_steps"] and interval > last_selection_interval:
                        bank = np.array(params["embeddings"][0])
                        child, parents, worst = replace_worst(bank, best_fitness)
                        params = {**params, "embeddings": jax.device_put_replicated(child, jax.local_devices())}
                        # The new embedding should start without the replaced row's Adam moments.
                        adam, schedule = opt_state[1]
                        adam = adam._replace(
                            mu={**adam.mu, "embeddings": adam.mu["embeddings"].at[:, worst].set(0)},
                            nu={**adam.nu, "embeddings": adam.nu["embeddings"].at[:, worst].set(0)},
                        )
                        opt_state = (opt_state[0], (adam, schedule))
                        write_json(out/f"generation_{generation:05d}.json", dict(
                            generation=generation, steps=steps, episodes=totals[0].tolist(),
                            wins=totals[1].tolist(), achievements=totals[2].tolist(),
                            fitness=best_fitness.tolist(), bank=bank.tolist(), elites=parents,
                            replaced=worst, next_codes=child.tolist()))
                        last_selection_interval = interval
                        generation += 1
                        age = 0
                        totals.fill(0)
                        best_fitness.fill(-1.)
            if evolutionary and not input_genes and age >= cfg["generation_updates"] and np.all(totals[0, 1:] >= slots):
                if not np.all(totals[0, 1:] == slots):
                    raise RuntimeError("A fitness lane contributed more than one episode to a generation")
                child, elites = select_bank(bank, totals, cfg, seed, generation)
                write_json(out/f"generation_{generation:05d}.json", dict(generation=generation, steps=steps,
                    episodes=totals[0].tolist(), wins=totals[1].tolist(), achievements=totals[2].tolist(),
                    fitness=score_bank(totals, cfg).tolist(), bank=bank.tolist(), elites=elites,
                    next_codes=child.tolist()))
                bank = child
                generation += 1
                age = 0
                totals.fill(0)
            warm_sps = len(warmed_durations)*batch_steps/sum(warmed_durations) if warmed_durations else None
            last = dict(warm_sps=warm_sps, warm_updates=len(warmed_durations),
                        segment_wall_sps=(steps-segment_start_steps)/(time.time()-run_start),
                        update_sps=batch_steps/duration, **dict(zip(METRICS, map(float, metrics))))
            if updates_done % cfg["log_every"] == 0 or steps >= label:
                progress("training", cohort_episodes=totals[0].tolist(), episodes=log_counts[0].astype(int).tolist(),
                         wins=log_counts[1].astype(int).tolist(), achievement_sums=log_counts[2].astype(int).tolist(),
                         reward_sums=log_counts[3].tolist())
                log_counts.fill(0)
        if steps < label:
            save(steps, "wallclock")
            progress("wallclock")
            return
        save(label, "complete" if label == target else "checkpoint")
    if args.smoke and steps >= target:
        if len(warmed_durations) < 16:
            raise RuntimeError("The throughput benchmark needs at least 16 synchronized post-warmup updates")
        if evolutionary and input_genes and not generation:
            raise RuntimeError("Smoke run never exercised embedding replacement")
        write_json(out/"benchmark_timings.json", dict(batch_steps=batch_steps, warmup_updates=8,
            timed_updates=len(warmed_durations), update_seconds=smoke_timings,
            warm_interval_seconds=sum(warmed_durations), warm_sps=warm_sps,
            median_sps=batch_steps/float(np.median(warmed_durations))))
    progress("complete" if steps >= target else "checkpoint")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, required=True)
    cli.add_argument("--arm", choices=("ppo", "epo"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--require-gpu", action="store_true")
    cli.add_argument("--smoke", action="store_true")
    cli.add_argument("--stop-at", type=int)
    cli.add_argument("--deadline", type=float, default=float("inf"))
    train(cli.parse_args())


if __name__ == "__main__":
    main()
