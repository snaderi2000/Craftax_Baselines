"""Frozen, causal event proposals for packed factual replay.

Fit once on training lanes. The state is self-contained, so the world model
can keep learning without moving event or context IDs during a comparison.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from models.clean_search import ACTIONS, CELLS, COLS, MOB_BITS, PLAYER_SIZE, ROWS, TILES

CODES = 64
_VERSION = 1
_FIELDS = ('grid', 'position', 'player', 'mean', 'scale', 'delta_scale',
           'expected', 'threshold', 'reward_floor', 'contexts', 'changes')


def _projectors(world_params):
    # Accept Flax variables, their params collection, or the saved world payload.
    params = world_params
    while 'params' in params:
        params = params['params']
    row = np.asarray(params['Dense_0']['kernel'], np.float32)
    player = np.asarray(params['Dense_1']['kernel'], np.float32)
    width = row.shape[1]
    if row.shape != (COLS * (TILES + MOB_BITS), width) or player.shape != (PLAYER_SIZE, width):
        raise ValueError('Expected native BranchTransformer input kernels')
    # Compress each learned projection onto its strongest output directions.
    # Neither game features nor auxiliary labels enter this basis.
    axes = np.linalg.svd(row, full_matrices=False)[2][:16].T
    player_axes = np.linalg.svd(player, full_matrices=False)[2][:16].T
    columns = (row @ axes).reshape(COLS, TILES + MOB_BITS, -1)
    bits = ((np.arange(1 << MOB_BITS)[:, None] >> np.arange(MOB_BITS)) & 1).astype(np.float32)
    # Sum the one-hot and bit contributions once per possible cell, avoiding
    # materializing 1,345-dimensional inputs for every replay comparison.
    grid = columns[:, :TILES, None] + (bits @ columns[:, TILES:])[:, None]
    # Put both observations in the *same* frame slot. Otherwise the position
    # embeddings alone would cause a change on an unchanged observation.
    positions = np.asarray(params['position'], np.float32)[-ROWS-1:-1]
    bias = np.asarray(params['Dense_0']['bias'], np.float32)
    return grid, (positions + bias) @ axes, player @ player_axes


@jax.jit
def _features(projection, before, after):
    grid, position, player = projection

    def encode(frame):
        terrain, mob, scalar = frame
        shape = (*terrain.shape[:-1], ROWS, COLS)
        cells = grid[jnp.arange(COLS), terrain.reshape(shape), mob.reshape(shape)]
        pooled = jnp.tanh(cells.sum(-2) + position).mean(-2)
        # The constant player bias cancels under centering and differencing.
        return jnp.concatenate((pooled, scalar @ player), axis=-1)

    current = encode(before)
    return current, encode(after) - current


def _inputs(block, rows=None):
    shape = block['action'].shape
    if len(shape) != 2 or 'delta' in block:
        raise ValueError('Expected a native [time, lane] replay block')
    before, after = [], []
    for key, width in (('terrain', CELLS), ('mob', CELLS), ('player', PLAYER_SIZE)):
        root, target = block['root_' + key], block[key]
        if (root.shape[:2] != shape or root.ndim != 4 or root.shape[-1] != width
                or target.shape != (*shape, width)):
            raise ValueError(f'Invalid native replay field {key}')
        before.append(root[..., -1, :] if rows is None else root[rows + (-1,)])
        after.append(target if rows is None else target[rows])
    return before, after


def _nearest(xp, x, centers):
    # Equivalent to minimizing squared Euclidean distance, without [N,64,D].
    return xp.argmax(2 * (x @ centers.T) - (centers ** 2).sum(-1), axis=-1)


def _codebook(x, rng):
    """Small deterministic k-means++ fit. Duplicate centers are fine for tiny pilots."""
    if len(x) > 8192:
        x = x[rng.choice(len(x), 8192, replace=False)]
    centers = np.repeat(x[rng.integers(len(x))][None], CODES, axis=0)
    distance = np.full(len(x), np.inf, np.float32)
    for i in range(1, CODES):
        np.minimum(distance, ((x - centers[i - 1]) ** 2).sum(-1), out=distance)
        total = distance.sum(dtype=np.float64)
        if total <= 1e-10:
            break
        centers[i] = x[rng.choice(len(x), p=distance.astype(np.float64) / total)]
    for _ in range(6):
        assignment = _nearest(np, x, centers)
        counts = np.bincount(assignment, minlength=CODES)
        sums = np.zeros_like(centers)
        np.add.at(sums, assignment, x)
        np.divide(sums, counts[:, None], out=centers, where=counts[:, None] > 0)
    return centers


@jax.jit
def _magnitude(delta, action, expected):
    # A bounded bonus for an unexpected effect of this action. A large
    # prediction residual on a stationary frame cannot trigger an event.
    actual = jnp.sqrt((delta ** 2).mean(-1))
    residual = jnp.sqrt(((delta - expected[action]) ** 2).mean(-1))
    return actual + 0.5 * jnp.minimum(actual, residual)


@jax.jit
def _classify(current, delta, action, mean, scale, delta_scale, expected, contexts, changes):
    z = jnp.clip((current - mean) / scale, -12, 12)
    d = jnp.clip(delta / delta_scale, -12, 12)
    return _nearest(jnp, z, contexts), _nearest(jnp, d, changes), _magnitude(d, action, expected)


def _random_boundary(block, seed):
    # Stateless mixing of time and lane makes held-out calls independent of
    # training calls. Supply absolute tick and lane for chunk-invariant sampling.
    t, b = block['action'].shape
    tick = np.asarray(block.get('tick', np.arange(t)[:, None])).astype(np.uint32)
    lane = np.asarray(block.get('lane', np.arange(b)[None])).astype(np.uint32)
    x = tick ^ (lane * np.uint32(0x9E3779B9)) ^ np.uint32(seed & 0xffffffff)
    x = (x ^ (x >> 16)) * np.uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * np.uint32(0x846CA68B)
    x = x ^ (x >> 16)
    return (x & 255) == 137  # 1 in 256, including low-change rows


class EventEncoder:
    """Train-only codebooks for context before and effect after an action."""

    def __init__(self, world_params, seed=0, reward_trigger=True):
        self.projection = _projectors(world_params)
        self.seed = int(seed)
        self.reward_trigger = bool(reward_trigger)
        self.fit = None

    def calibrate(self, block):
        """Fit once on a training-only warmup block, prior to any held-out calls."""
        if self.fit is not None:
            raise RuntimeError('Event encoder is already frozen')
        rng = np.random.default_rng(self.seed)
        shape = block['action'].shape
        count = int(np.prod(shape))
        if not count:
            raise ValueError('Calibration requires at least one training transition')
        take = rng.choice(count, min(count, 32768), replace=False)
        rows = np.unravel_index(take, shape)
        current, delta = jax.device_get(_features(self.projection, *_inputs(block, rows)))
        action = np.asarray(block['action'])[rows]
        reward = np.abs(np.asarray(block['reward'])[rows])
        if not all(np.isfinite(x).all() for x in (current, delta, reward)):
            raise ValueError('Nonfinite calibration data')
        mean = current.mean(0, dtype=np.float64).astype(np.float32)
        scale = np.maximum(current.std(0), 1e-3)
        # A quiet channel should not amplify numerical drift into a boundary.
        delta_scale = np.maximum(delta.std(0), np.maximum(.05 * scale, 1e-3))
        z = np.clip((current - mean) / scale, -12, 12)
        d = np.clip(delta / delta_scale, -12, 12)
        expected = np.zeros((ACTIONS, d.shape[-1]), np.float32)
        np.add.at(expected, action, d)
        expected /= np.bincount(action, minlength=ACTIONS)[:, None] + 16
        size = np.asarray(_magnitude(d, action, expected))
        threshold = np.float32(max(.05, np.quantile(size, .97)))
        floor = np.float32(max(1e-6, np.quantile(reward, .99)))
        # Give the tail explicit representation, even if frequent transitions
        # outnumber large changes by orders of magnitude. No reward label is
        # used in assigning a code, including when the trigger is enabled.
        contexts = _codebook(z, rng)
        pool = d[rng.choice(count, min(count, 4096), replace=False)]
        tail = d[np.argsort(size)[-max(1, count // 20):]]
        changes = _codebook(np.concatenate((pool, tail)), rng)
        self.fit = (mean, scale, delta_scale, expected, threshold, floor, contexts, changes)
        return self

    def transform(self, block):
        """Return NumPy arrays [time,lane]. An event ID of -1 means no proposal.

        Optional tick, lane and prev_reward arrays are aligned with action.
        Without them the first row is treated as an episode start and random
        boundaries use block-local indices. No subsequent row is consulted.
        """
        if self.fit is None:
            raise RuntimeError('Calibrate the event encoder on training data first')
        mean, scale, delta_scale, expected, threshold, floor, contexts, changes = self.fit
        current, delta = _features(self.projection, *_inputs(block))
        context, effect, size = jax.device_get(_classify(
            current, delta, block['action'], mean, scale, delta_scale, expected, contexts, changes))
        strength = size / threshold
        salience = np.where(strength > 1.0001, strength, 0.)
        salience = np.maximum(salience, .25 * _random_boundary(block, self.seed))
        if self.reward_trigger:
            reward = np.asarray(block['reward'])
            if 'prev_reward' in block:
                previous = np.asarray(block['prev_reward'])
            else:
                previous = np.zeros_like(reward)
                previous[1:] = np.where(np.asarray(block['done'])[:-1], 0, reward[:-1])
            onset = ((np.abs(reward) >= floor)
                     & ((np.abs(previous) < floor) | (np.sign(previous) != np.sign(reward))))
            salience = np.maximum(salience, np.where(onset, 2., 0.))
        return dict(event=np.where(salience > 0, effect, -1).astype(np.int32),
                    salience=salience.astype(np.float32), context=context.astype(np.int32))

    def save(self, path):
        if self.fit is None:
            raise RuntimeError('Cannot save an uncalibrated encoder')
        with Path(path).open('wb') as f:
            np.savez(f, version=_VERSION, seed=self.seed, reward_trigger=self.reward_trigger,
                     **dict(zip(_FIELDS, self.projection + self.fit)))


def load(path):
    """Restore the frozen projection and both codebooks without a model checkpoint."""
    with np.load(path, allow_pickle=False) as data:
        if int(data['version']) != _VERSION:
            raise ValueError('Unsupported event encoding version')
        encoder = EventEncoder.__new__(EventEncoder)
        encoder.seed = int(data['seed'])
        encoder.reward_trigger = bool(data['reward_trigger'])
        encoder.projection = tuple(data[k] for k in _FIELDS[:3])
        encoder.fit = tuple(data[k] for k in _FIELDS[3:])
        return encoder
