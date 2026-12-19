"""Train from per-episode symbolic traces and compare both rollout decoders on held-out episodes."""
import argparse
from dataclasses import asdict
import json
import os
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from .data import read_episode, sample_windows
from .model import Config, GRID_SIZE, SymbolicWorldModel, imagine, metrics, split_observation


def save_model(path, model, params, context):
    payload = dict(version=1, config=asdict(model.cfg), context=context,
                   params=jax.device_get(params))
    with NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(serialization.msgpack_serialize(payload))
        stream.flush()
        os.link(stream.name, path)


def load_model(path):
    payload = serialization.msgpack_restore(Path(path).read_bytes())
    if payload['version'] != 1:
        raise ValueError('Unknown symbolic model checkpoint version')
    return SymbolicWorldModel(Config(**payload['config'])), payload['params'], payload['context']


def update(state, data, axis=None):
    def objective(params):
        out = state.apply_fn({'params': params}, data['obs'], data['action'])
        values = metrics(out, data)
        return sum(values.values()), values
    (_, values), grad = jax.value_and_grad(objective, has_aux=True)(state.params)
    if axis is not None:
        grad, values = jax.lax.pmean((grad, values), axis)
    return state.apply_gradients(grads=grad), values


class TrainingWindows:
    """Shuffle non-overlapping windows per epoch, including the last partial stride."""
    def __init__(self, episodes, width, rng):
        self.episodes = episodes
        self.width = width
        self.rng = rng
        self.fields = sorted(set.intersection(*(set(ep) for ep in episodes)))
        pairs = []
        for i, ep in enumerate(episodes):
            last = len(ep['action']) - width
            if last < 0:
                continue
            starts = list(range(0, last+1, width))
            if starts[-1] != last:
                starts.append(last)
            pairs.extend((i, start) for start in starts)
        if not pairs:
            raise ValueError('No valid training windows')
        self.pairs = np.array(pairs, dtype=np.int32)
        self.order = self.rng.permutation(len(pairs))
        self.offset = 0

    def batch(self, count):
        chunks = []
        while count:
            n = min(count, len(self.order) - self.offset)
            chunks.append(self.order[self.offset:self.offset+n])
            self.offset += n
            count -= n
            if self.offset == len(self.order):
                self.order = self.rng.permutation(len(self.pairs))
                self.offset = 0
        windows = self.pairs[np.concatenate(chunks)]
        out = {k: np.stack([self.episodes[i][k][t:t+self.width] for i, t in windows])
               for k in self.fields}
        out['next_obs'] = np.stack([self.episodes[i]['obs'][t+1:t+1+self.width] for i, t in windows])
        return out


def evaluate(model, params, context, episodes, args):
    rng = np.random.default_rng(args.seed)
    width = context + args.horizon - 1
    def run(history, actions, key, itc):
        return imagine(model, params, history, actions[:, :context-1], actions[:, context-1:],
                       key, itc=itc)
    run = jax.jit(run, static_argnums=(3,))
    totals = {name: {} for name in ('last_observation', 'plain', 'itc')}
    for i in range(args.eval_batches):
        data = sample_windows(episodes, width, args.eval_batch or args.batch, rng)
        target = data['next_obs'][:, context-1:]
        terrain, entities, _ = split_observation(target)
        start_terrain, _, _ = split_observation(data['obs'][:, context-1])
        original_hp = data['obs'][:, context-1:context, GRID_SIZE+12]
        for name, accum in totals.items():
            history = data['obs'][:, :context]
            if name == 'last_observation':
                predicted = jnp.broadcast_to(history[:, -1:], target.shape)
            else:
                key = jax.random.fold_in(jax.random.PRNGKey(args.seed), i)
                predicted = run(history, data['action'], key, name == 'itc')['obs']
            pred_terrain, pred_entities, _ = split_observation(predicted)
            mob_cells = (entities != 0) | (pred_entities != 0)
            for h in sorted({0, args.horizon-1}):
                def record(metric, hits, count):
                    k = f'step_{h+1}/{metric}'
                    a, b = accum.get(k, (0, 0))
                    accum[k] = a+int(hits), b+int(count)
                record('terrain_accuracy', (terrain[:, h] == pred_terrain[:, h]).sum(), terrain[:, h].size)
                changed = terrain[:, h] != start_terrain
                record('changed_cell_terrain_accuracy',
                       ((terrain[:, h] == pred_terrain[:, h]) & changed).sum(), changed.sum())
                m = mob_cells[:, h]
                record('occupied_cell_accuracy', ((entities[:, h] == pred_entities[:, h]) & m).sum(), m.sum())
                hurt = target[:, h, GRID_SIZE+12] < original_hp[:, 0] - .05
                predicts_hurt = predicted[:, h, GRID_SIZE+12] < original_hp[:, 0] - .05
                record('health_loss_recall', (hurt & predicts_hurt).sum(), hurt.sum())
                record('health_loss_precision', (hurt & predicts_hurt).sum(), predicts_hurt.sum())
    for name, values in totals.items():
        print(json.dumps({'decoder': name, 'events': {k: {'hits': a, 'total': b,
              'rate': a/b if b else None} for k, (a,b) in values.items()}}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--train', type=Path, nargs='+')
    mode.add_argument('--load', type=Path)
    p.add_argument('--valid', type=Path, nargs='+', required=True)
    p.add_argument('--save', type=Path)
    for flag, default in [('updates', 1000), ('context', 4), ('batch', 8), ('width', 128),
                          ('layers', 3), ('heads', 4), ('horizon', 5), ('eval-batches', 8)]:
        p.add_argument('--'+flag, type=int, default=default)
    p.add_argument('--eval-batch', type=int, help='Evaluation windows per batch (default: training batch)')
    p.add_argument('--devices', type=int, default=1, help='Number of local devices for synchronous training')
    p.add_argument('--seed', type=int, default=0)
    args = p.parse_args()
    if min(args.context, args.updates, args.batch, args.horizon, args.eval_batches) < 1:
        p.error('Update, context, batch and evaluation counts must be positive')
    valid = [read_episode(f) for f in args.valid]
    if args.train:
        if not args.save or args.save.exists():
            p.error('Supply a new --save path for the trained checkpoint')
        if {f.resolve() for f in args.train} & {f.resolve() for f in args.valid}:
            p.error('Use separate training and validation episodes')
        train = [read_episode(f) for f in args.train]
        cfg = Config(args.width, args.heads, args.layers,
                     all('motion' in e for e in train), all('achievements' in e for e in train))
        model, context = SymbolicWorldModel(cfg), args.context
        rng = np.random.default_rng(args.seed)
        if args.devices < 1 or args.devices > jax.local_device_count() or args.batch % args.devices:
            p.error('Devices must be available and evenly divide the global batch')
        windows = TrainingWindows(train, context, rng)
        batch = windows.batch(args.batch)
        params = model.init(jax.random.PRNGKey(args.seed), batch['obs'], batch['action'])['params']
        print(json.dumps(dict(config=asdict(cfg), context=context,
                              training_transitions=sum(len(ep['action']) for ep in train), windows=len(windows.pairs),
                              global_batch=args.batch, devices=args.devices, parameters=sum(v.size for v in jax.tree.leaves(params)))), flush=True)
        state = TrainState.create(apply_fn=model.apply, params=params, tx=optax.adamw(3e-4))
        if args.devices > 1:
            devices = jax.local_devices()[:args.devices]
            state = jax.device_put_replicated(state, devices)
            optimize = jax.pmap(partial(update, axis='devices'), axis_name='devices', devices=devices)
        else:
            optimize = jax.jit(update)
        for i in range(args.updates):
            if i:
                batch = windows.batch(args.batch)
            if args.devices > 1:
                batch = {k:v.reshape(args.devices, -1, *v.shape[1:]) for k,v in batch.items()}
            state, losses = optimize(state, batch)
            if i % 100 == 0 or i+1 == args.updates:
                report = {k: float(np.asarray(v).flat[0]) for k,v in losses.items()}
                if not all(np.isfinite(list(report.values()))):
                    raise FloatingPointError(report)
                print(json.dumps(dict(update=i+1, losses=report)), flush=True)
        params = jax.tree.map(lambda v: v[0], state.params) if args.devices > 1 else state.params
        save_model(args.save, model, params, context)
        model, params, context = load_model(args.save)
    else:
        model, params, context = load_model(args.load)
    evaluate(model, params, context, valid, args)


if __name__ == '__main__':
    main()
