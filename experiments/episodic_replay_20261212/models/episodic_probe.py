"""Sparse action interventions for online native rollouts.

Each of four predictors fits Bernoulli frequencies in (context, action) bins
from an independently sampled half of the non-holdout lanes per rollout.
The context is an eight-bit random hyperplane hash of the current observation.
Outcomes are changes in those bits, reward signs and the termination flag.
Counts decay by 1% per rollout, with one randomized prior observation per
bin to express uncertainty about untried actions. All predictors stay frozen
throughout collection. No branch labels, environment copies or extra steps.

Use mean marginal Jensen-Shannon divergence in nats, H(mean p) - mean H(p).
Predictors agreeing on a noisy outcome score zero. Small samples and hash
collisions can still cause disagreement, so this is an uncertainty proxy.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from models.clean_search import ACTIONS, OBS_SIZE, _grid


HOLDOUT = 8
PERIOD = 128
HEADS = 4
BITS = 8
OUTCOMES = BITS + 3


class Committee(NamedTuple):
    projection: jnp.ndarray
    prior: jnp.ndarray
    counts: jnp.ndarray  # Number of trials followed by successes for each outcome.


def initialize(key):
    projection_key, prior_key = jax.random.split(key)
    shape = (HEADS, 2**BITS, ACTIONS)
    return Committee(
        jax.random.normal(projection_key, (OBS_SIZE, BITS), dtype=jnp.float32),
        jax.random.uniform(prior_key, (*shape, OUTCOMES), dtype=jnp.float32,
                           minval=0.1, maxval=0.9),
        jnp.zeros((*shape, 1 + OUTCOMES), jnp.float32),
    )


def _context(bits):
    return (bits.astype(jnp.int32) << jnp.arange(BITS, dtype=jnp.int32)).sum(-1)


def fit(state, observations, factual, key):
    """Consume one [time, lane] rollout after it ends, excluding held-out lanes."""
    obs = observations[:, HOLDOUT:]
    nxt = jnp.concatenate((_grid(factual['terrain'][:, HOLDOUT:],
                                 factual['mob'][:, HOLDOUT:]),
                           factual['player'][:, HOLDOUT:]), -1)
    action = factual['action'][:, HOLDOUT:]
    reward = factual['reward'][:, HOLDOUT:]
    done = factual['done'][:, HOLDOUT:]
    bits = obs @ state.projection > 0
    flips = bits != (nxt @ state.projection > 0)
    targets = jnp.concatenate((jnp.ones_like(done[..., None]), flips,
                               (reward > 0)[..., None], (reward < 0)[..., None],
                               done[..., None]), -1).astype(jnp.float32)
    # Sample whole lanes to keep nearby correlated observations together.
    use = jax.random.bernoulli(key, 0.5, (HEADS, 1, action.shape[1], 1))
    counts = (state.counts * 0.99).at[:, _context(bits), action, :].add(
        targets[None] * use)
    return state._replace(counts=counts)


def disagreement(state, observations):
    """Return one score per candidate action for each supplied observation."""
    context = _context(observations @ state.projection > 0)
    counts = state.counts[:, context]
    p = (counts[..., 1:] + state.prior[:, context]) / (counts[..., :1] + 1.)

    def entropy(x):
        x = jnp.clip(x, 1e-7, 1. - 1e-7)
        return -x * jnp.log(x) - (1. - x) * jnp.log1p(-x)

    js = entropy(p.mean(0)) - entropy(p).mean(0)
    return jnp.maximum(js.mean(-1), 0.)


def schedule(batch_size, step):
    """Rotate through eligible lanes once per 128 non-holdout interactions."""
    n = batch_size - HOLDOUT
    if n <= 0:
        raise ValueError('Probing requires at least one lane beyond the 8 held out')
    start = step * n // PERIOD
    end = (step + 1) * n // PERIOD
    slots = start + jnp.arange((n + PERIOD - 1) // PERIOD)
    return HOLDOUT + slots % n, slots < end


def intervene(state, obs, action, step, key, mode):
    """Replace only scheduled samples, retaining the exact external proposal."""
    if mode not in ('random', 'disagreement'):
        raise ValueError(f'Unknown probe mode {mode!r}')
    lanes, valid = schedule(obs.shape[0], step)
    score = disagreement(state, obs[lanes])
    logits = (jnp.log(score + 1e-6) if mode == 'disagreement'
              else jnp.zeros_like(score))
    proposed = jax.random.categorical(key, logits).astype(action.dtype)
    chosen = jnp.take_along_axis(score, proposed[:, None], -1)[:, 0]
    mask = jnp.zeros(action.shape, bool).at[lanes].set(valid)
    info = {
        'probe_mask': mask,
        'probe_logits': jnp.zeros((*action.shape, ACTIONS), logits.dtype).at[lanes].set(logits),
        'probe_score': jnp.zeros(action.shape, score.dtype).at[lanes].set(valid * chosen),
        'probe_max': jnp.zeros(action.shape, score.dtype).at[lanes].set(valid * score.max(-1)),
    }
    return jnp.where(mask, action.at[lanes].set(proposed), action), info
