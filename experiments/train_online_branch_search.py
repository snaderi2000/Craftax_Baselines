"""Co-train the branch transformer and recurrent PPO on the same real interactions."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState
from orbax.checkpoint import PyTreeCheckpointer

from ppo_rnn_og import make_train
from ppo_data_parallel import AXIS
from ppo_experiment_config import Experiment
from run_reward_shaped_architectures import inference_config
from models.all_action_search import BranchTransformer, MOTION, shifted
from experiments.online_branch_replay import Replay
from experiments.online_action_lift_replay import ActionLiftZipfReplay
from experiments.train_branch_transformer import transition_losses, unpack


def per_item_transition_losses(out, batch):
    """Per-transition scalar loss matching transition_losses(), shape (B,)."""
    ce = optax.softmax_cross_entropy_with_integer_labels
    bce = optax.sigmoid_binary_cross_entropy
    delta = batch['delta']
    motion = (delta[..., None, :] == MOTION).all(-1).argmax(-1)
    player = batch['player']
    total = (
        ce(out['motion'], motion).mean(-1)
        + ce(out['counts'], jnp.rint(10 * player[..., :16]).astype(int)).mean((-2, -1))
        + ce(out['facing'], player[..., 16:20].argmax(-1)).mean(-1)
        + bce(out['sleep'], player[..., 21]).mean(-1)
        + jnp.square(out['light'] - player[..., 20]).mean(-1)
        + optax.huber_loss(out['reward'], batch['reward']).mean(-1)
        + bce(out['done'], batch['done']).mean(-1)
    )
    for key, classes in [('terrain', 17), ('mob', 16)]:
        previous, valid = shifted(batch['root_' + key][:, -1], motion)
        target = jnp.where(valid & (previous == batch[key]), classes, batch[key])
        total = total + ce(out[key], target).mean((-2, -1))
    return total


def world_updates(state, batches, *, uniform=0, targeted=0, score_sharding=None, return_item_losses=False):
    def loss_and_items(params, batch):
        out = state.apply_fn(params, unpack(batch))
        selected = jax.tree.map(lambda x: x[jnp.arange(len(x)), batch['action']][:, None], out)
        targets = {k: v if k.startswith('root_') else v[:, None] for k, v in batch.items()}
        scalar = transition_losses(selected, targets)[0]
        if return_item_losses:
            return scalar, jax.lax.stop_gradient(per_item_transition_losses(selected, targets))
        return scalar, jnp.zeros((1,), dtype=scalar.dtype)

    def update(model, batch):
        stats = {}
        if targeted:
            from experiments.branch_prediction_surprise import select_surprising
            batch, stats = select_surprising(model.params, model.apply_fn, batch, uniform, targeted, score_sharding)
        (value, item_losses), grad = jax.value_and_grad(loss_and_items, has_aux=True)(model.params, batch)
        return model.apply_gradients(grads=grad), (value, stats, item_losses)

    return jax.lax.scan(update, state, batches)


def run(args):
    spec = json.loads(args.preset.read_text())
    base = Experiment.load(args.preset.with_name(spec['ppo_reference']))
    if 'rewards' in spec:
        base = replace(base, rewards=replace(base.rewards, **spec['rewards']))
        base.validate()
    cfg = inference_config(base.metadata(base.architectures[0], ROOT, sys.executable))
    gpus = spec['arms'][args.arm]
    devices = jax.local_devices()
    if len(devices) != len(gpus) or any(d.platform != 'gpu' for d in devices):
        raise RuntimeError(f'Expected GPUs {gpus}; got {devices}')
    mesh = Mesh(np.array(devices), (AXIS,))
    replicated = NamedSharding(mesh, PartitionSpec())
    cfg.update(BRANCH_MODEL=None, DATA_PARALLEL_DEVICES=len(devices), ONLINE_BRANCH_REPLAY=True,
               _DATA_PARALLEL_ACTIVE=True, DEBUG=False, SAVE_POLICY=False, USE_WANDB=False)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # Exclusively create the config so a second process cannot overwrite the run.
    with (out/'config.json').open('x') as f:
        json.dump(dict(arm=args.arm, gpus=gpus, world=spec, policy=cfg), f, indent=2)
    batch_steps = base.batch_steps
    total = cfg['TOTAL_TIMESTEPS']//batch_steps
    milestones = {min(total, (n+batch_steps-1)//batch_steps) for n in base.checkpoint_milestones} | {total}
    key = jax.random.split(jax.random.PRNGKey(base.seed), 1)[0]
    use_zipf = args.arm == 'zipf'
    if use_zipf:
        replay = ActionLiftZipfReplay(
            spec['replay_rollouts'],
            cfg['NUM_ENVS'],
            spec['world_seed'],
            min_effect_episodes=spec.get('min_effect_episodes', 2),
            **spec.get('zipf_kwargs', {}),
        )
    else:
        replay = Replay(spec['replay_rollouts'], cfg['NUM_ENVS'], spec['world_seed'],
                        args.arm=='paired', min_effect_episodes=spec.get('min_effect_episodes', 2))
    from functools import partial
    targeted = spec['surprise_targeted'] if args.arm == 'surprise' else 0
    uniform = spec['world_batch'] - targeted
    draw_count = uniform + (spec['surprise_candidates'] if targeted else 0)
    if not (0 <= targeted < spec['world_batch'] <= draw_count):
        raise ValueError('Invalid surprise replay budget')
    with mesh:
        train = make_train(cfg)
        init = jax.jit(lambda k: train(k), in_shardings=replicated)
        advance = jax.jit(lambda runner, weights: train(key, (runner, weights)))
        model = BranchTransformer()
        params = model.init(jax.random.PRNGKey(spec['world_seed']), jnp.zeros((1,4,1364)))
        wm = TrainState.create(apply_fn=model.apply, params=params, tx=optax.adamw(spec['world_lr']))
        wm = jax.device_put(wm, replicated)
        fit = jax.jit(
            partial(
                world_updates,
                uniform=uniform,
                targeted=targeted,
                score_sharding=replicated,
                return_item_losses=use_zipf,
            ),
            in_shardings=(replicated, NamedSharding(mesh, PartitionSpec(None, AXIS))),
            out_shardings=(replicated, replicated),
        )
        runner = init(jax.device_put(key, replicated))
        print('Initialized fresh PPO and world model; compiling rollout and updates.', flush=True)
        start = time.monotonic()
        cumulative_pairs = 0
        max_updates = args.max_updates if args.max_updates is not None else total
        for u in range(1, min(total, max_updates)+1):
            runner, metrics, factual = advance(runner, wm.params)
            replay.add(jax.device_get(factual))
            if use_zipf:
                data, pairs, pair_folders = replay.sample(draw_count, spec['world_updates_per_rollout'])
            else:
                data, pairs = replay.sample(draw_count, spec['world_updates_per_rollout'])
                pair_folders = None
            wm, (losses, sampling_stats, item_losses) = fit(wm, data)
            if use_zipf and pair_folders:
                replay.update_losses(pair_folders, jax.device_get(item_losses))
            loss = float(losses.mean())
            if not np.isfinite(loss):
                raise FloatingPointError(f'Nonfinite world-model loss at update {u}')
            cumulative_pairs += pairs
            if u <= 3 or u % 25 == 0 or u in milestones or u == max_updates:
                record = dict(ppo_updates=u, world_updates=int(wm.step), real_steps=u*batch_steps,
                              world_loss=loss, targeted_pairs=cumulative_pairs, pairs_last_rollout=pairs,
                              ratio_error=float(metrics['training/planner_ratio_error']),
                              sps=round(u*batch_steps/(time.monotonic()-start)))
                if targeted:
                    record.update({k: float(v.mean()) for k, v in sampling_stats.items()})
                    record['surprise_slots'] = int(wm.step) * targeted
                if use_zipf:
                    record.update(replay.last_stats)
                if not all(np.isfinite(v) for v in record.values()):
                    raise FloatingPointError(record)
                print(json.dumps(record), flush=True)
                with (out/'progress.jsonl').open('a') as f:
                    print(json.dumps(record), file=f)
            if u in milestones:
                steps = u*batch_steps
                ckpt = out/'policies'/str(steps)
                ckpt.parent.mkdir(exist_ok=True)
                with PyTreeCheckpointer() as writer:
                    writer.save(str(ckpt), jax.device_get(runner[0]))
                wm_path = out/f'world-{steps}.msgpack'
                wm_path.write_bytes(serialization.msgpack_serialize(dict(version=1, params=jax.device_get(wm.params))))
                eval_cfg = out/f'inference-{steps}.json'
                eval_cfg.write_text(json.dumps(dict(cfg, BRANCH_MODEL=str(wm_path)), indent=2))
    if args.max_updates is not None:
        return
    # Replace this process so evaluation can reclaim all training allocations.
    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['CUDA_VISIBLE_DEVICES'].split(',')[0]
    os.execv(sys.executable, [sys.executable, '-u', str(ROOT/'evaluate_reward_shaped_ppo.py'),
             '--checkpoint', str(ckpt), '--config-json', str(eval_cfg), '--out', str(out/'final_eval'),
             '--episodes', str(base.evaluation.final_episodes), '--batch', str(base.evaluation.batch),
             '--seed', str(base.evaluation.seed), '--temperature', '1'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--preset', type=Path, default=ROOT/'experiments/ppo_presets/online_outcome_pair_200m.json')
    p.add_argument('--arm', choices=('uniform','paired','surprise','zipf'), required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--max-updates', type=int, default=None)
    run(p.parse_args())
