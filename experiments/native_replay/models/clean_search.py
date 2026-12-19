"""Learn one-step branches from native Craftax Classic symbolic observations.

History is the last four observations only. The current action is a query,
never a feature of history or the predicted successor. Each grid cell is
predicted directly. Training records only the transition that occurred.
"""

from math import prod
from pathlib import Path

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn, serialization, struct

from wrappers import GymnaxWrapper


ACTIONS, CONTEXT = 17, 4
ROWS, COLS, TILES, MOB_BITS = 7, 9, 17, 4
CELLS = ROWS * COLS
GRID_SIZE = CELLS * (TILES + MOB_BITS)
PLAYER_SIZE = 22
OBS_SIZE = GRID_SIZE + PLAYER_SIZE
GROUP_NAMES = ('terrain', 'mob', 'counts', 'facing', 'light', 'sleep', 'reward', 'done')
CHECKPOINT_VERSION = 2


def _require_native(obs):
    if obs.shape[-1] != OBS_SIZE:
        raise ValueError(f'Expected {OBS_SIZE} native values, got {obs.shape[-1]}')


def grid_codes(obs):
    """Pack the native one-hot terrain and four occupancy bits losslessly."""
    _require_native(obs)
    grid = obs[..., :GRID_SIZE].reshape(*obs.shape[:-1], CELLS, TILES + MOB_BITS)
    terrain = grid[..., :TILES].argmax(-1)
    mob = (grid[..., TILES:].astype(jnp.int32) << jnp.arange(MOB_BITS)).sum(-1)
    return terrain.astype(jnp.uint8), mob.astype(jnp.uint8)


def _grid(terrain, mob):
    bits = (mob[..., None].astype(jnp.int32) >> jnp.arange(MOB_BITS)) & 1
    return jnp.concatenate((jax.nn.one_hot(terrain, TILES), bits), -1).reshape(
        *terrain.shape[:-1], GRID_SIZE)


def unpack(batch):
    if 'delta' in batch:
        raise ValueError('Replay must be collected with the native observation wrapper')
    obs = jnp.concatenate((_grid(batch['root_terrain'], batch['root_mob']),
                           batch['root_player']), -1)
    _require_native(obs)
    return obs


@struct.dataclass
class HistoryState:
    env_state: object
    history: object


class PlanningHistory(GymnaxWrapper):
    """Place inside auto-reset so the next episode starts with a clean history."""
    def reset(self, key, params):
        obs, state = self._env.reset(key, params)
        _require_native(obs)
        return obs, HistoryState(state, jnp.repeat(obs[None], CONTEXT, axis=0))

    def step(self, key, state, action, params):
        obs, nxt, reward, done, info = self._env.step(key, state.env_state, action, params)
        _require_native(obs)
        history = jnp.concatenate((state.history[1:], obs[None]))
        return obs, HistoryState(nxt, history), reward, done, info


class FactualHistory(PlanningHistory):
    def step(self, key, state, action, params):
        obs, nxt, reward, done, info = super().step(key, state, action, params)
        terrain, mob = grid_codes(obs)
        before_terrain, before_mob = grid_codes(state.history)
        record = dict(root_terrain=before_terrain, root_mob=before_mob,
                      root_player=state.history[:, GRID_SIZE:],
                      terrain=terrain, mob=mob, player=obs[GRID_SIZE:])
        return obs, nxt, reward, done, dict(info, world_transition=record)


class BranchTransformer(nn.Module):
    """Shared history encoder with independent queries for each possible action."""
    width: int = 96

    @nn.compact
    def __call__(self, history, *, selected_actions=None, feature_actions=None):
        if history.ndim != 3 or history.shape[1:] != (CONTEXT, OBS_SIZE):
            raise ValueError(f'Expected [batch,{CONTEXT},{OBS_SIZE}] native history')
        b, w = history.shape[0], self.width
        rows = history[..., :GRID_SIZE].reshape(b, CONTEXT, ROWS, GRID_SIZE // ROWS)
        rows = nn.Dense(w)(rows)
        player = nn.Dense(w)(history[..., GRID_SIZE:])[:, :, None]
        tokens = jnp.concatenate((rows, player), axis=2).reshape(b, CONTEXT * (ROWS + 1), w)
        tokens += self.param('position', nn.initializers.normal(.02), tokens.shape[1:])
        for _ in range(2):
            x = nn.LayerNorm()(tokens)
            tokens += nn.MultiHeadDotProductAttention(num_heads=4)(x, x)
            tokens += nn.Dense(w)(nn.gelu(nn.Dense(2 * w)(nn.LayerNorm()(tokens))))
        queries = self.param('actions', nn.initializers.normal(.02), (ACTIONS, w))
        if selected_actions is not None and feature_actions is not None:
            raise ValueError('Only one action selector may be used')
        ids = selected_actions if selected_actions is not None else feature_actions
        if ids is None:
            actions = jnp.broadcast_to(queries, (b, ACTIONS, w))
        else:
            if ids.shape != (b,):
                raise ValueError('Need one selected action per history')
            actions = queries[ids, None, :]
        x = actions + nn.MultiHeadDotProductAttention(num_heads=4)(actions, nn.LayerNorm()(tokens))
        x += nn.Dense(w)(nn.gelu(nn.Dense(2 * w)(nn.LayerNorm()(x))))
        x = nn.LayerNorm()(x)
        if ids is not None:
            x = x[:, 0]
        if feature_actions is not None:
            return x

        def head(name, *shape):
            return nn.Dense(prod(shape), name=name)(x).reshape(*x.shape[:-1], *shape)

        return dict(terrain=head('terrain', CELLS, TILES),
                    mob=head('mob', CELLS, 1 << MOB_BITS),
                    counts=head('counts', 16, 10),
                    facing=head('facing', 4),
                    light=nn.sigmoid(head('light')),
                    sleep=head('sleep'), reward=head('reward'), done=head('done'))


def decode(output, history):
    """Decode the predicted next observation, reward and termination per action."""
    _require_native(history)
    grid = _grid(output['terrain'].argmax(-1), output['mob'].argmax(-1))
    obs = jnp.concatenate((grid, output['counts'].argmax(-1) / 10,
                           jax.nn.one_hot(output['facing'].argmax(-1), 4),
                           output['light'][..., None], (output['sleep'] > 0)[..., None]), axis=-1)
    _require_native(obs)
    return obs, output['reward'], output['done'] > 0


def _errors(out, batch):
    if 'delta' in batch or batch['player'].shape[-1] != PLAYER_SIZE:
        raise ValueError('Expected a native replay target')
    # Compatible with JAX 0.4.23 on V100 as well as newer Optax runtimes.
    def ce(logits, labels):
        return -jnp.take_along_axis(jax.nn.log_softmax(logits), labels[..., None], axis=-1)[..., 0]
    bce = optax.sigmoid_binary_cross_entropy
    player = batch['player']
    if player.shape[:-1] != out['reward'].shape:
        raise ValueError('Each prediction needs a matching target')
    return dict(terrain=ce(out['terrain'], batch['terrain'].astype(jnp.int32)),
                mob=ce(out['mob'], batch['mob'].astype(jnp.int32)),
                counts=ce(out['counts'], jnp.rint(10 * player[..., :16]).astype(jnp.int32)),
                facing=ce(out['facing'], player[..., 16:20].argmax(-1)),
                light=out['light'] - player[..., 20],
                sleep=bce(out['sleep'], player[..., 21]),
                reward=out['reward'] - batch['reward'],
                done=bce(out['done'], batch['done'].astype(jnp.float32)))


def transition_losses(out, batch):
    """All observed fields contribute to the model objective in every replay arm."""
    errors = _errors(out, batch)
    errors['reward'] = optax.huber_loss(errors['reward'])
    errors['light'] = jnp.square(errors['light'])
    means = {name: errors[name].mean() for name in GROUP_NAMES}
    return sum(means.values()), means


def surprise_groups(out, batch):
    """Per-transition errors in GROUP_NAMES order. Shape [batch, 8] for a factual batch."""
    errors = _errors(out, batch)
    # The earlier surprise experiment used the four largest grid errors and
    # the worst player count. Keep those reductions for the new controls.
    for name in ('terrain', 'mob'):
        errors[name] = jax.lax.top_k(errors[name], 4)[0].mean(-1)
    errors['counts'] = errors['counts'].max(-1)
    for name in ('reward', 'light'):
        errors[name] = jnp.abs(errors[name])
    return jnp.stack([errors[name] for name in GROUP_NAMES], axis=-1)


def prediction_surprise(out, batch):
    return surprise_groups(out, batch).sum(-1)


def make_branches(mode, env, model_path=None):
    """Frozen evaluator. No environment state is consulted for branch prediction."""
    if mode != 'transformer':
        raise ValueError('The native-observation study only supports learned branches')
    payload = serialization.msgpack_restore(Path(model_path).read_bytes())
    if payload.get('version') != CHECKPOINT_VERSION:
        raise ValueError('Expected a v2 native branch checkpoint')
    params = payload['params']
    net = BranchTransformer()

    def learned(state, keys):
        return decode(net.apply(params, state.history), state.history)

    return learned


def search_bonus(net, params, hidden, branches, gamma, weight):
    """Use the baseline planner's reward and discounted critic scoring rule."""
    obs, reward, done = branches
    _require_native(obs)
    b, a, f = obs.shape
    carry = jnp.repeat(hidden, a, axis=0)
    _, _, value = net.apply(params, carry, (obs.reshape(1, b * a, f), jnp.zeros((1, b * a), bool)))
    value = jnp.where(done, 0., value.reshape(b, a))
    reward = reward - reward.mean(axis=-1, keepdims=True)
    value = value - value.mean(axis=-1, keepdims=True)
    return 2 * (reward + jnp.clip(weight * gamma * value, -.5, .5))


def record_examples(*args, **kwargs):
    raise ValueError('Simulated branch export is disabled for the native observation benchmark')
