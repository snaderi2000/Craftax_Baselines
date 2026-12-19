"""CPU integration check. Optionally export four tiny, consecutive offline blocks."""
import argparse
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['WANDB_MODE'] = 'disabled'

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.episodic_memory import lanes
from experiments.event_features import EventEncoder
from experiments.stream import StreamReader, StreamWriter
from models.clean_search import BranchTransformer, CONTEXT, OBS_SIZE, transition_losses, unpack
from ppo_rnn_og import make_train


SEED = 190


def trace(cfg, key, params):
    for mode in ('off', 'random', 'disagreement'):
        train = make_train(dict(cfg, EPISODIC_PROBE=mode), on_demand_resets=True)
        runner = jax.eval_shape(train, key)
        after, metrics, facts = jax.eval_shape(lambda r, w: train(key, (r, w)), runner, params)
        assert runner[2].shape == after[2].shape == (256, 1345)
        assert facts['action'].shape == (64, 256)
        assert ('training/probe_count' in metrics) == (mode != 'off')
        if mode != 'off':
            assert metrics['training/probe_count'].shape == ()
            assert metrics['training/probe_disagreement'].shape == ()
        print('Production trace OK', mode, facts['action'].shape, flush=True)


@jax.jit
def warmup(model, training):
    # One fit on the 128 eligible transitions available before the fork.
    batch = {k: v.reshape((-1,) + v.shape[2:]) for k, v in training.items()}

    def loss(params):
        prediction = model.apply_fn(params, unpack(batch), selected_actions=batch['action'])
        return transition_losses(prediction, batch)[0]

    value, grad = jax.value_and_grad(loss)(model.params)
    return model.apply_gradients(grads=grad), value


def check(stream=None, trace_only=False):
    assert jax.default_backend() == 'cpu'
    if stream is not None and stream.exists():
        raise FileExistsError(stream)
    cfg = json.loads(Path(__file__).with_name('reset_recipe.json').read_text())['config']
    cfg['SEED'] = SEED
    key = jax.random.split(jax.random.PRNGKey(SEED), 1)[0]
    net = BranchTransformer()
    params = net.init(jax.random.PRNGKey(SEED * 100 + 1), jnp.zeros((1, CONTEXT, OBS_SIZE)))
    model = TrainState.create(apply_fn=net.apply, params=params, tx=optax.adamw(.0003))
    trace(cfg, key, model.params)
    if trace_only:
        return

    small = dict(cfg, NUM_ENVS=16, NUM_STEPS=16, NUM_MINIBATCHES=2, UPDATE_EPOCHS=1,
                 EPISODIC_PROBE='disagreement')
    train = make_train(small, on_demand_resets=True)
    runner = jax.jit(train)(key)
    advance = jax.jit(lambda r, w: train(key, (r, w)))
    for i in range(5 if stream is not None else 1):
        runner, metrics, facts = jax.block_until_ready(advance(runner, model.params))
        ratio = float(metrics['training/planner_ratio_error'])
        count = int(metrics['training/probe_count'])
        score = float(metrics['training/probe_disagreement'])
        maximum = float(metrics['training/probe_max_disagreement'])
        assert facts['action'].shape == (16, 16) and runner[2].shape == (16, 1345)
        assert int(runner[0].step) == 2 * (i + 1)
        assert count == 1 and 0 <= ratio < 1e-3, (count, ratio)
        assert 0 <= score <= maximum <= np.log(2) + 1e-6
        assert float(runner[-2].counts[..., 0].sum()) > 0
        print('CPU PPO update', i + 1, 'probes', count, 'ratio error', ratio,
              'disagreement', score, flush=True)
        if stream is None:
            continue
        facts = jax.device_get(facts)
        if i == 0:
            training = lanes(facts, 8)
            model, loss = warmup(model, training)
            assert int(model.step) == 1 and np.isfinite(float(loss))
            encoder = EventEncoder(model.params, seed=SEED).calibrate(training)
            policy = runner[0]
            writer = StreamWriter(stream, policy, model, encoder, SEED)
        else:
            writer.append(facts)
    if stream is not None:
        writer.close()
        reader = StreamReader(stream)
        saved_policy, saved_model = reader.restore(policy, model)
        assert int(saved_policy.step) == 2 and int(saved_model.step) == 1
        assert sum(1 for _ in reader) == 4 and reader.steps == reader.lanes == 16
        print('Verified four consecutive 16 x 16 blocks at', stream, flush=True)
    print('EPISODIC PPO CHECK PASSED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--stream', type=Path, help='New directory for a short CPU test stream')
    group.add_argument('--trace-only', action='store_true')
    args = parser.parse_args()
    check(args.stream, args.trace_only)
