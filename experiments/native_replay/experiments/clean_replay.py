"""Select targeted replay rows using factual prediction losses.

Each row holds nonnegative errors for one observed transition, grouped by
model output. The caller samples the uniform part of the batch separately.
No action has a special meaning. Only the model's *executed* action matters.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp


class Progress(NamedTuple):
    mass: jax.Array       # [action], discounted probe-batch support
    gain: jax.Array       # [action, feature], weighted gain sums
    gain2: jax.Array      # [action, feature], weighted second moments


def init_progress(n_features, n_actions=17):
    zeros = jnp.zeros((n_actions, n_features), jnp.float32)
    return Progress(zeros[:, 0], zeros, zeros)


def _matrix(actions, losses):
    losses = jnp.asarray(losses, jnp.float32)
    if losses.ndim == 1:
        losses = losses[:, None]
    if losses.ndim != 2 or actions.shape != losses.shape[:1]:
        raise ValueError("Expected actions [N] and losses [N,F] or [N]")
    return losses


def action_surprise(actions, losses, n_actions=17):
    """Return row counts [A] and mean losses [A,F]. Absent actions have count 0."""
    losses = _matrix(actions, losses)
    membership = jax.nn.one_hot(actions, n_actions, dtype=jnp.float32).T
    count = membership.sum(axis=1)
    means = (membership @ losses) / jnp.maximum(1., count[:, None])
    return count, means


def update_progress(state, actions, before, after, decay=0.97):
    """Score a real fit on the SAME held-out transitions before and after it.

    Use a fresh probe excluded from the fit. Update *after* selection and fit,
    so the resulting priorities affect only later batches. Each probe gets at
    most one unit of support per action, even for highly correlated rows.
    """
    n_actions = state.mass.shape[0]
    count, old = action_surprise(actions, before, n_actions)
    _, new = action_surprise(actions, after, n_actions)
    if old.shape != state.gain.shape or new.shape != old.shape:
        raise ValueError("Probe features must match progress state")
    gain = (old - new) / (old + new + 1e-4)
    support = count / (count + 4.)
    return Progress(decay * state.mass + support,
                    decay * state.gain + support[:, None] * gain,
                    decay * state.gain2 + support[:, None] * gain**2)


def progress_weights(state):
    """Bounded [A,F] multipliers. Sparse or erratic gains stay near neutral.

    Subtract a noise allowance based on the RMS gain and discounted support.
    This is a heuristic, not a confidence interval. The 0.005 damping term
    prevents minuscule, consistent improvements from getting full weight.
    """
    support = state.mass[:, None]
    denom = jnp.maximum(1., support)
    mean = state.gain / denom
    rms = jnp.sqrt(state.gain2 / denom)
    gain = jnp.maximum(0., mean - rms / jnp.sqrt(denom))
    return 1. + .25 * (support / (support + 4.)) * gain / (rms + .005)


def select_indices(mode, actions, losses, k, state=None, key=None):
    """Return k distinct indices. Keep mode and k static under jit.

    raw       Largest total prediction errors.
    action    Percentiles within the sampled action, with one global pseudo-peer.
    progress  Action percentiles adjusted by progress on relevant features.

    Pass a fresh key to randomize ties. Otherwise draw order breaks ties.
    The ranking comparison is quadratic in the candidate count, intended for
    pools of ~256, never the full replay buffer.
    """
    losses = _matrix(actions, losses)
    n = actions.shape[0]
    if mode not in ("raw", "action", "progress") or not 0 <= k <= n:
        raise ValueError("Invalid replay mode or target count")
    order = jnp.arange(n, dtype=jnp.int32)
    if key is not None:
        order = jax.random.permutation(key, order)
        actions, losses = actions[order], losses[order]
    scores = losses.sum(axis=1)
    if mode == "raw":
        return order[jax.lax.top_k(scores, k)[1]]

    # Compare each row with all peers, with stable ties in draw order.
    i = jnp.arange(n)
    beats = ((scores[:, None] > scores[None, :]) |
             ((scores[:, None] == scores[None, :]) & (i[:, None] < i[None, :])))
    same = actions[:, None] == actions[None, :]
    global_rank = beats.sum(1) / max(1, n - 1)
    # n_a - 1 real peers + one pseudo-peer. A singleton uses its global rank.
    rank = ((beats & same).sum(1) + global_rank) / same.sum(1)
    if mode == "progress":
        if state is None or state.gain.shape[1] != losses.shape[1]:
            raise ValueError("Progress replay needs a matching progress state")
        # Apply AFTER ranking. Before ranking a per-action multiplier would
        # cancel out. Only give credit for the features driving this error.
        boost = progress_weights(state)[actions] - 1.
        rank *= 1. + (boost * losses).sum(1) / jnp.maximum(scores, 1e-8)
    return order[jax.lax.top_k(rank, k)[1]]
