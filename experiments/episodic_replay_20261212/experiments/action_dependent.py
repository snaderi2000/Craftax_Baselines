"""Prioritize factual errors in fields sensitive to the model's action query.

Uses all 17 learned predictions at the same native observation history.
Only the executed action has labels. Disagreement across actions estimates
predicted sensitivity, not the true causal influence of an action.
"""

from math import log

import jax
import jax.numpy as jnp

from models.clean_search import ACTIONS, GROUP_NAMES, _errors


FLOOR = 0.25


def _entropy(p):
    return -(p * jnp.log(jnp.maximum(p, 1e-30))).sum(axis=-1)


def _sensitivity(logits):
    """Square root of normalized Jensen-Shannon divergence, one value per field."""
    p = jax.nn.softmax(logits.astype(jnp.float32), axis=-1)
    divergence = _entropy(p.mean(axis=1)) - _entropy(p).mean(axis=1)
    maximum = log(min(ACTIONS, p.shape[-1]))
    # Eliminate roundoff from the entropy subtraction for identical branches.
    ratio = jnp.where(divergence > 1e-6, divergence / maximum, 0.)
    return jnp.sqrt(jnp.clip(ratio, 0., 1.))


def dependent_scores(all_outputs, batch):
    """Compute [B] priorities from the native model's [B,17,...] predictions.

    The 25% floor keeps some weight on action-insensitive errors, including
    effects the model has yet to discover. Scalar heads predict point values.
    Light is in [0,1], so its standard deviation is at most 0.5. Reward has
    no fixed range here, so tanh bounds its spread in native reward units.
    """
    action = batch['action']
    if action.ndim != 1 or any(all_outputs[k].shape[:2] != (action.shape[0], ACTIONS)
                               for k in GROUP_NAMES):
        raise ValueError('Need all action predictions and one executed action per row')
    idx = jnp.arange(action.shape[0])
    actual = {k: all_outputs[k][idx, action] for k in GROUP_NAMES}
    errors = _errors(actual, batch)
    scores = []
    for k in GROUP_NAMES:
        x = all_outputs[k]
        if k in ('done', 'sleep'):
            sensitivity = _sensitivity(jnp.stack([jnp.zeros_like(x), x], axis=-1))
        elif k == 'light':
            sensitivity = jnp.clip(2 * jnp.std(x, axis=1), 0., 1.)
        elif k == 'reward':
            sensitivity = jnp.tanh(jnp.std(x, axis=1))
        else:
            sensitivity = _sensitivity(x)
        weighted = jnp.abs(errors[k]) * (FLOOR + (1. - FLOOR) * sensitivity)
        # Reduce only after weighting, so a single unresponsive cell with a
        # large error cannot set the priority of the entire output group.
        if k in ('terrain', 'mob'):
            weighted = jax.lax.top_k(weighted, 4)[0].mean(axis=-1)
        elif k == 'counts':
            weighted = weighted.max(axis=-1)
        scores.append(weighted)
    return jax.lax.stop_gradient(jnp.stack(scores, axis=-1).sum(axis=-1))


def select_dependent(all_outputs, batch, k):
    """Return k distinct pool indices in descending priority. Keep k static."""
    if not 0 <= k <= batch['action'].shape[0]:
        raise ValueError('Invalid target count')
    return jax.lax.top_k(dependent_scores(all_outputs, batch), k)[1].astype(jnp.int32)
