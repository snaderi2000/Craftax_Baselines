"""PPO with causal attention over completed trajectory segments of a frozen Craftax trail agent."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import trajectory_concepts_ppo as ppo
from experiments.trajectory_concepts_offline import load_worker
from flax import linen as nn, serialization
import jax
import jax.numpy as jnp
import numpy as np
from symbolic_map_memory import simulator_state


SLOTS = 64
PLAYER = slice(1323, 1345)
MOTION = slice(1362, 1364)  # Wrapper supplies (horizontal, vertical) actual displacement.
ACTIONS = slice(1345, 1362)
SUMMARY_SIZE = 21 + 22
TOKEN_SIZE = SUMMARY_SIZE + 22 + 17
READ_SIZE = TOKEN_SIZE + 4  # relative x, y, age, current-observation marker


def observable_summary(obs):
    grid = obs[..., :1323].reshape((*obs.shape[:-1], 63, 21))
    return jnp.concatenate((grid.mean(-2), obs[..., PLAYER]), -1)


def current_token(obs):
    stats = obs[..., PLAYER]
    return jnp.concatenate((observable_summary(obs), jnp.zeros_like(stats), obs[..., ACTIONS]), -1)


class History(NamedTuple):
    lane: ppo.Lane
    tokens: object
    locations: object
    valid: object
    position: object

    @property
    def done(self):
        return self.lane.done

    @property
    def world(self):
        return self.lane.world

    @property
    def state(self):
        return self.lane.state


def remember(frame, lane, token, position, completed):
    # Newest first; completed applies only to live lanes that used the entire horizon.
    new_tokens = jnp.concatenate((token[:, None], frame.tokens[:, :-1]), axis=1)
    new_locations = jnp.concatenate((position[:, None], frame.locations[:, :-1]), axis=1)
    new_valid = jnp.concatenate((jnp.ones_like(completed[:, None]), frame.valid[:, :-1]), axis=1)
    return History(lane, ppo.select(completed, new_tokens, frame.tokens),
                   ppo.select(completed, new_locations, frame.locations),
                   ppo.select(completed, new_valid, frame.valid), position)


def pack_read(frame, base_features, variant):
    batch = base_features.shape[0]
    now = current_token(frame.lane.obs)
    if variant == 'attention':
        content = frame.tokens
        offsets = (frame.locations - frame.position[:, None]).astype(jnp.float32) / 64.
    else:
        # The current-only comparator gets identical slot availability, age and learned computations.
        content = jnp.broadcast_to(now[:, None], frame.tokens.shape)
        offsets = jnp.zeros(frame.locations.shape, jnp.float32)
    contents = jnp.concatenate((now[:, None], content), axis=1)
    offsets = jnp.concatenate((jnp.zeros((batch, 1, 2)), offsets), axis=1)
    # A slot stores a completed segment ending at its location. The latest stored
    # endpoint is the current tick; segment start was one horizon earlier.
    ages = jnp.r_[0., jnp.arange(SLOTS, dtype=jnp.float32)/SLOTS]
    current = jnp.r_[1., jnp.zeros(SLOTS)]
    annotation = jnp.broadcast_to(jnp.stack((ages, current), -1), (batch, SLOTS+1, 2))
    tokens = jnp.concatenate((contents, offsets, annotation), -1)
    valid = jnp.concatenate((jnp.ones((batch, 1), bool), frame.valid), axis=1)
    return jnp.concatenate((base_features, tokens.reshape((batch, -1)), valid.astype(jnp.float32)), -1)


class MemoryHead(nn.Module):
    width: int
    base_size: int
    attention_width: int

    @nn.compact
    def __call__(self, features, *, diagnostics=False):
        base = nn.LayerNorm(use_scale=False, use_bias=False)(features[..., :self.base_size])
        count = SLOTS+1
        tokens = features[..., self.base_size:-count].reshape((*features.shape[:-1], count, READ_SIZE))
        valid = features[..., -count:] > .5
        query = nn.Dense(self.attention_width, name='query')(base)
        keys = nn.tanh(nn.Dense(self.attention_width, name='keys')(tokens))
        values = nn.tanh(nn.Dense(self.attention_width, name='values')(tokens))
        scores = jnp.einsum('...c,...sc->...s', query, keys) / self.attention_width ** .5
        attention = jax.nn.softmax(jnp.where(valid, scores, -jnp.inf), -1)
        readout = jnp.einsum('...s,...sc->...c', attention, values)
        x = nn.tanh(nn.Dense(self.width)(jnp.concatenate((base, readout), -1)))
        logits = nn.Dense(17, kernel_init=nn.initializers.zeros, name='actor')(x)
        value = nn.Dense(1, kernel_init=nn.initializers.zeros, name='critic')(x)[..., 0]
        if diagnostics:
            return logits, value, attention
        return logits, value


class MemorySimulator(ppo.Simulator):
    def __init__(self, trail, head, settings, variant):
        super().__init__(trail, head, settings, "manager")
        self.variant = variant

    def reset(self, world_keys):
        lane = super().reset(world_keys)
        n = len(world_keys)
        return History(lane, jnp.zeros((n, SLOTS, TOKEN_SIZE), jnp.float32),
                       jnp.zeros((n, SLOTS, 2), jnp.int32), jnp.zeros((n, SLOTS), bool),
                       jnp.zeros((n, 2), jnp.int32))

    def head_values(self, parent, params, frame):
        lane = frame.lane
        h, logits, base = self.trail.policy(parent, lane.obs, lane.hidden, lane.done)
        features = pack_read(frame, base, self.variant)
        choices, value = self.head.apply(params, features)
        return h, logits, features, choices, value

    def decision(self, parent, worker, params, frame, salt):
        lane = frame.lane
        h0, logits0, features, choices, value = self.head_values(parent, params, frame)
        choice = jax.vmap(jax.random.categorical)(
            ppo.stream_keys(lane.world, simulator_state(lane.state).timestep, 3, salt), choices)
        code = jnp.where(choice == 16, -1, choice)
        lp = ppo.log_probability(choices, choice)
        n = len(choice)
        def step(carry, tick):
            current, total, steps, summaries, actions, position = carry
            def policy(_):
                hidden, logits, _ = self.trail.policy(parent, current.obs, current.hidden, current.done)
                return hidden, logits
            hidden, logits = jax.lax.cond(tick == 0, lambda _: (h0, logits0), policy, operand=None)
            logits = logits + self.scale * self.worker_residual(worker, current.obs[..., :1345], code)
            timestep = simulator_state(current.state).timestep
            action = jax.vmap(jax.random.categorical)(ppo.stream_keys(current.world, timestep, 1, salt), logits)
            obs, state, reward, done, _ = self.step_batch(
                ppo.stream_keys(current.world, timestep, 2, salt), current.state, action, self.trail.env.default_params)
            live = ~current.done
            updated = ppo.select(live, ppo.Lane(obs, state, hidden, current.world, done), current)
            return (updated, total + jnp.where(live, self.gamma ** tick * reward, 0.),
                    steps+live.astype(jnp.int32), summaries + observable_summary(obs)*live[:, None],
                    actions + jax.nn.one_hot(action, 17)*live[:, None],
                    position + jnp.where(live[:, None], obs[..., MOTION], 0.).astype(jnp.int32)), None
        start = (lane, jnp.zeros(n), jnp.zeros(n, jnp.int32), jnp.zeros((n, SUMMARY_SIZE)),
                 jnp.zeros((n, 17)), frame.position)
        (new, reward, steps, summary, acts, position), _ = jax.lax.scan(
            step, start, jnp.arange(self.horizon))
        denom = jnp.maximum(steps, 1)[:, None]
        token = jnp.concatenate((summary/denom, new.obs[..., PLAYER]-lane.obs[..., PLAYER], acts/denom), -1)
        continued = remember(frame, new, token, position, (steps == self.horizon) & ~new.done)
        terminal = new.done & ~lane.done
        record = ppo.Transition(features, logits0, choice, lp, value, reward,
                                jnp.where(new.done, 0., self.gamma ** steps), steps, terminal,
                                terminal & simulator_state(new.state).achievements.all(-1))
        return continued, record

def diagnostics(head, params, rows):
    x = rows.features[:, :32].reshape((-1, rows.features.shape[-1]))
    logits, _, weights = head.apply(params, x, diagnostics=True)
    count = SLOTS+1
    raw = x[:, head.base_size:-count].reshape((-1, count, READ_SIZE))
    # Share the same history lengths and age/marker features in the counterfactual.
    empty = jnp.broadcast_to(raw[:, :1, :TOKEN_SIZE], raw[..., :TOKEN_SIZE].shape)
    replacement = jnp.concatenate((empty, jnp.zeros_like(raw[..., TOKEN_SIZE:TOKEN_SIZE+2]), raw[..., -2:]), -1)
    masked = jnp.concatenate((x[:, :head.base_size], replacement.reshape((len(x), -1)), x[:, -count:]), -1)
    other, _ = head.apply(params, masked)
    has_past = x[:, -count+1:].sum(-1) > 0
    tv = .5 * abs(jax.nn.softmax(logits) - jax.nn.softmax(other)).sum(-1)
    return jnp.stack((has_past.mean(), weights[:, 1:].sum(-1).mean(),
                      (has_past * tv).sum() / jnp.maximum(1, has_past.sum())))


def check_smoke_features(rows, mode, first):
    features = np.asarray(rows.features)
    valid = features[..., -(SLOTS+1):].astype(bool)
    if not valid[..., 0].all():
        raise RuntimeError("Missing current observation token")
    if first and valid[0, :, 1:].any():
        raise RuntimeError("History was visible before any completed clip")
    if first:
        unbroken = ~np.asarray(rows.complete[0])
        if unbroken.any() and not valid[1, unbroken, 1].all():
            raise RuntimeError("First completed nonterminal segment missing from next decision")
    for k in range(1, len(valid)):
        reset = np.asarray(rows.complete[k-1])
        if reset.any() and valid[k, reset, 1:].any():
            raise RuntimeError("Temporal history crossed an episode reset")
    base_size = features.shape[-1] - (SLOTS+1)*(READ_SIZE+1)
    ts = features[..., base_size:-(SLOTS+1)].reshape((*features.shape[:-1], SLOTS+1, READ_SIZE))
    if mode == 'current_only' and (not np.all(ts[..., :, :TOKEN_SIZE] == ts[..., :1, :TOKEN_SIZE])
                                   or np.any(ts[..., TOKEN_SIZE:TOKEN_SIZE+2])):
        raise RuntimeError("Current-only comparator exposed old observations or locations")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    raw = json.loads(args.config.read_text())
    cfg = {**ppo.DEFAULTS, 'attention_width':32, **raw.get('online', {}), **raw.get('memory', {})}
    if cfg['segment_length'] != 20:
        raise ValueError("This study stores 20-step clips")
    if args.mode == 'smoke':
        # Keep real 20-step clips and 64 bank slots for the integration check.
        cfg.update(num_envs=2, num_segments=2, max_steps=90, checkpoints=[], eval_worlds=2,
                   intermediate_worlds=2, eval_batch=2, eval_max_steps=40, update_epochs=1,
                   minibatches=1, log_every=1, max_hours=1)
    ppo.check_settings(cfg, False)
    if os.environ.get('TRAJECTORY_REQUIRE_GPU') == '1' and jax.default_backend() != 'gpu':
        raise RuntimeError('Requested GPU experiment without a GPU backend')
    out = args.out.resolve()
    source = args.source.resolve() if args.source else None
    model_path, parent_path = ppo.parent_paths()
    model_path = Path(raw.get('parent_config', model_path)).resolve()
    parent_path = Path(raw.get('parent_checkpoint', parent_path)).resolve()
    worker_digest = sha(args.worker)
    source_run = None
    if source:
        source_run = json.loads((source/'run.json').read_text())
        if source_run['variant'] != args.variant or source_run['seed'] != args.seed:
            raise ValueError('Source variant/seed disagrees with requested model')
        if source_run['worker_sha256'] != worker_digest or source_run['parent_checkpoint'] != str(parent_path):
            raise ValueError('Source frozen parent/worker differs from requested source')
        cfg = dict(source_run['settings'])
    if args.eval_worlds is not None and args.mode not in ('eval', 'ablate'):
        raise ValueError('--eval-worlds applies to separate frozen evaluations')
    panel = ppo.world_panel(cfg)
    if args.eval_worlds is not None and not 0 < args.eval_worlds <= len(panel):
        raise ValueError('Requested evaluation worlds must fit source panel')
    if source is not None:
        source_summary = json.loads((source/'evaluation'/str(args.target_step)/'summary.json').read_text())
        if source_summary['target_steps'] != args.target_step:
            raise ValueError('Requested milestone and source summary disagree')
        actual = int(source_summary['actual_steps'])
        checkpoint = source/'checkpoints'/f'{actual}.msgpack'
    else:
        actual, checkpoint = 0, None
    variant = 'current_only' if args.mode == 'ablate' else args.variant
    run_manifest = dict(study='trajectory_memory', variant=args.variant, evaluation_variant=variant,
                        source=str(source) if source else None, source_checkpoint=str(checkpoint) if checkpoint else None,
                        source_checkpoint_sha256=sha(checkpoint) if checkpoint else None,
                        parent_config=str(model_path), parent_config_sha256=sha(model_path), parent_checkpoint=str(parent_path),
                        worker=str(args.worker.resolve()), worker_sha256=worker_digest, seed=args.seed,
                        eval_count_override=args.eval_worlds, slots=SLOTS, read_token_dimensions=READ_SIZE,
                        head_input='Frozen SRU recurrent state, current visible player statistics, current fading trail',
                        bank='Completed same-episode clips only. Mean local tile channels and player statistics, player change, action frequencies, relative endpoint and age.',
                        settings=cfg)
    if (out/'run.json').exists() and json.loads((out/'run.json').read_text()) != run_manifest:
        raise ValueError(f'Output directory belongs to a different run: {out}')
    ppo.write_json(out/'run.json', run_manifest)
    def status(stage, **metrics):
        ppo.write_json(out/'progress.json', {**metrics, 'stage':stage, 'updated':time.time()})
        print(stage, metrics, flush=True)
    status('loading')
    started = time.monotonic()
    trail = ppo.FrozenTrail(model_path)
    parent = trail.load(parent_path)
    worker = load_worker(args.worker)
    base_size = trail.config['LAYER_SIZE'] + 85
    head = MemoryHead(cfg['width'], base_size, cfg['attention_width'])
    initializer = jnp.zeros((1, base_size + (SLOTS+1)*(READ_SIZE+1)))
    params = head.init(jax.random.PRNGKey(args.seed), initializer)
    opt, update = ppo.make_update(head, cfg, False)
    opt_state = opt.init(params)
    sim = MemorySimulator(trail, head, cfg, variant)
    full_eval = jax.jit(lambda p, w, m, keys: sim.episode_batch(p,w,m,keys,cfg['eval_seed'],cfg['eval_max_steps']))
    if checkpoint:
        params, _ = serialization.from_bytes((params,opt_state), checkpoint.read_bytes())
        worlds = len(panel) if args.eval_worlds is None else args.eval_worlds
        result = ppo.evaluate(out/'evaluation'/str(args.target_step),full_eval,parent,worker,params,
                              panel[:worlds],cfg,actual,args.target_step)
        status('complete', **result)
        return
    updates = 0
    latest = out/'latest.json'
    def save():
        path = out/'checkpoints'/f'{actual}.msgpack'
        path.parent.mkdir(exist_ok=True)
        ppo.write_atomic(path,serialization.to_bytes((params,opt_state)))
        ppo.write_json(latest,dict(steps=actual,updates=updates,checkpoint=str(path.relative_to(out))))
    if latest.exists():
        info = json.loads(latest.read_text())
        actual, updates = info['steps'], info['updates']
        params, opt_state = serialization.from_bytes((params,opt_state), (out/info['checkpoint']).read_bytes())
    else:
        save()
    goals = sorted({0,cfg['max_steps'],*(int(x) for x in cfg['checkpoints'] if 0 < x < cfg['max_steps'])})
    def evaluate_due(previous):
        for target in goals:
            if previous < target <= actual:
                worlds = cfg['eval_worlds'] if target == cfg['max_steps'] else cfg['intermediate_worlds']
                status('evaluation',training_steps=actual,target_steps=target,worlds=worlds)
                ppo.evaluate(out/'evaluation'/str(target),full_eval,parent,worker,params,
                             panel[:worlds],cfg,actual,target)
    missing = [k for k in goals if k <= actual and not (out/'evaluation'/str(k)/'summary.json').exists()]
    if missing:
        evaluate_due(min(missing)-1)
    if actual >= cfg['max_steps']:
        status('complete',training_steps=actual,updates=updates)
        return
    key = jax.random.fold_in(jax.random.PRNGKey(args.seed),updates)
    worlds = jax.random.split(jax.random.fold_in(key,7812),cfg['num_envs'])
    frame = jax.jit(sim.reset)(worlds)
    collect = jax.jit(lambda p,w,m,f: sim.collect(p,w,m,f,cfg['num_segments'],args.seed))
    attention_stats = jax.jit(lambda p,data: diagnostics(head,p,data))
    status('training',training_steps=actual,updates=updates)
    while actual < cfg['max_steps']:
        previous = actual
        frame, rows, bootstrap = collect(parent,worker,params,frame)
        if args.mode == 'smoke':
            check_smoke_features(rows, variant, updates == 0)
        params, opt_state, measures = update(
            params,opt_state,rows,bootstrap,jax.random.fold_in(jax.random.PRNGKey(args.seed),updates))
        steps, loss_metrics = jax.device_get((rows.steps.sum(), measures))
        if not np.isfinite(loss_metrics).all():
            raise FloatingPointError(f'Nonfinite PPO loss on update {updates}')
        actual += int(steps)
        updates += 1
        if updates == 1 or updates % cfg['log_every'] == 0:
            hist, mass, decision_tv = map(float, attention_stats(params,rows))
            data = dict(training_steps=actual,updates=updates,loss=float(loss_metrics[0]),
                        entropy=float(loss_metrics[-1]),fraction_with_prior_clip=hist,
                        mean_prior_attention_mass=mass,erased_history_command_tv_when_history_present=decision_tv)
            with (out/'training.jsonl').open('a') as log:
                log.write(json.dumps(data, allow_nan=False)+'\n')
            status('training', **data)
        if any(previous < target <= actual for target in goals):
            save()
            evaluate_due(previous)
        if time.monotonic()-started >= cfg['max_hours']*3600 and actual < cfg['max_steps']:
            save()
            status('time_limit',training_steps=actual,updates=updates)
            return
    if args.mode == 'smoke':
        payload = json.loads(latest.read_text())['checkpoint']
        restored, _ = serialization.from_bytes((params,opt_state), (out/payload).read_bytes())
        if not all(np.array_equal(a,b) for a,b in zip(jax.tree_util.tree_leaves(params),jax.tree_util.tree_leaves(restored))):
            raise RuntimeError('Failed to restore trained attention parameters')
    status('complete',training_steps=actual,updates=updates)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--worker',type=Path,required=True)
    parser.add_argument('--variant',choices=('attention','current_only'),required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--seed',type=int,default=71)
    parser.add_argument('--mode',choices=('train','smoke','ablate','eval'),default='train')
    parser.add_argument('--source',type=Path)
    parser.add_argument('--target-step',type=int)
    parser.add_argument('--eval-worlds',type=int)
    args = parser.parse_args()
    if args.mode in ('ablate','eval'):
        if args.source is None or args.target_step is None or args.target_step < 0:
            parser.error('Frozen evaluations require --source and --target-step')
        if args.out.resolve() == args.source.resolve() or args.source.resolve() in args.out.resolve().parents:
            parser.error('Frozen evaluation outputs must be outside the source directory')
        if args.mode == 'ablate' and args.variant != 'attention':
            parser.error('Use --variant attention with --mode ablate')
    elif args.source or args.target_step is not None:
        parser.error('--source and --target-step are for frozen evaluation')
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
