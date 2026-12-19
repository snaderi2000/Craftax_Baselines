"""Two controls for targeted Craftax replay. The uniform rows are drawn separately."""
from typing import NamedTuple

import jax
import jax.numpy as jnp


N_ACTIONS, N_GROUPS = 17, 8


def _check(actions, errors, k):
    if actions.ndim != 1 or errors.shape != (actions.shape[0], N_GROUPS):
        raise ValueError("Expected action IDs [N] and per-group surprise [N,8]")
    if not 0 <= k <= actions.shape[0]:
        raise ValueError("Target count must be between zero and the number of candidates")


def select_fixed(actions, errors, k):
    """Take the best k//4 movement requests and k-k//4 others by raw surprise.

    Backfill from the opposite set when a quota exceeds available rows. Only
    this arm has a movement quota. Under jit, keep k static.
    """
    _check(actions, errors, k)
    scores = errors.sum(axis=1)
    movement = (actions >= 1) & (actions <= 4)
    available = movement.sum()
    others = actions.shape[0] - available
    take = jnp.maximum(jnp.minimum(k // 4, available), k - others)
    # Both lists have static length. The quota above excludes every masked
    # padding index, even when one group is completely absent.
    moves = jax.lax.top_k(jnp.where(movement, scores, -jnp.inf), k)[1]
    rest = jax.lax.top_k(jnp.where(movement, -jnp.inf, scores), k)[1]
    i = jnp.arange(k, dtype=jnp.int32)
    chosen = jnp.where(i < take, moves, rest[jnp.maximum(i - take, 0)])
    return chosen[jax.lax.top_k(scores[chosen], k)[1]].astype(jnp.int32)


class Learning(NamedTuple):
    mass: jax.Array   # [action] discounted support in probe batches
    gain: jax.Array   # [action, group] weighted sum of signed relative gains
    gain2: jax.Array  # [action, group] weighted sum of squared gains


def init_learning():
    zeros = jnp.zeros((N_ACTIONS, N_GROUPS), jnp.float32)
    return Learning(zeros[:, 0], zeros, zeros)


def update_learning(state, actions, before, after):
    """Observe a fit on a fresh, paired probe excluded from world-model replay.

    Call once after fitting. The new state influences only later batches.
    Compute the relative reduction of mean surprise for each action and group.
    Each rollout contributes at most one unit of support per action because
    rows from a single trajectory are correlated.
    """
    _check(actions, before, 0)
    _check(actions, after, 0)
    member = jax.nn.one_hot(actions, N_ACTIONS, dtype=jnp.float32).T
    count = member.sum(axis=1)
    support = count / (count + 4.)
    before, after = before.astype(jnp.float32), after.astype(jnp.float32)
    delta = member @ (before - after)
    total = member @ (before + after)
    gain = delta / (total + 1e-3 * jnp.maximum(1., count[:, None]))
    decay = .97
    return Learning(decay * state.mass + support,
                    decay * state.gain + support[:, None] * gain,
                    decay * state.gain2 + support[:, None] * gain**2)


def learning_weights(state):
    """Heuristic multipliers in [1,4] for sustained gains on held-out rows.

    Scale mean gain by its RMS and the square root of discounted support.
    An RMS floor of 1e-4 damps negligible changes. Ignore the first unit of
    evidence so one favorable probe cannot boost an action. The support
    factor shrinks sparse or stale estimates. This is not a significance test.
    """
    mass = state.mass[:, None]
    evidence = state.gain / jnp.sqrt(state.gain2 + mass * 1e-8 + 1e-12)
    bonus = jnp.tanh(jnp.maximum(0., evidence - 1.))
    return 1. + 3. * (mass / (mass + 4.)) * bonus


def select_learnable(state, actions, errors, k):
    """Top k sums of raw errors times learned action/group weights. Keep k static."""
    _check(actions, errors, k)
    scores = (errors * learning_weights(state)[actions]).sum(axis=1)
    return jax.lax.top_k(scores, k)[1].astype(jnp.int32)
