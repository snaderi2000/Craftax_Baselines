"""Match two nearby same-action Craftax transitions to their observed effects."""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from models.actor_critic import ActorCritic


class TransitionPairs(NamedTuple):
    obs_a: jax.Array
    obs_b: jax.Array
    action: jax.Array
    delta_a: jax.Array
    delta_b: jax.Array
    valid: jax.Array


def effect(obs, next_obs):
    """Classic symbolic observation change, excluding the penultimate daylight scalar."""
    delta = next_obs - obs
    return jnp.concatenate((delta[..., :-2], delta[..., -1:]), axis=-1)


def make_batch(obs, next_obs, actions, done, key, batch_size):
    """Pair nonterminal transitions 1–8 steps apart in the same environment and episode."""
    steps, envs = actions.shape
    key_lag, key_draw = jax.random.split(key)
    time = jnp.arange(steps)[:, None]
    env = jnp.arange(envs)[None, :]
    lag = jax.random.randint(key_lag, actions.shape, 1,
                             jnp.maximum(2, jnp.minimum(9, steps - time)))
    later = jnp.minimum(time + lag, steps - 1)
    terminals = jnp.concatenate((jnp.zeros((1, envs), dtype=jnp.int32),
                                 jnp.cumsum(done, axis=0, dtype=jnp.int32)), axis=0)
    eligible = ((time + lag < steps) & (actions == actions[later, env])
                & (terminals[later + 1, env] == terminals[time, env]))
    flat_indices = jnp.nonzero(eligible.ravel(), size=steps * envs, fill_value=0)[0]
    count = eligible.sum()
    draws = jax.random.randint(key_draw, (batch_size,), 0, jnp.maximum(1, count))
    first, env = jnp.divmod(flat_indices[draws], envs)
    second = later[first, env]
    obs_a, obs_b = obs[first, env], obs[second, env]
    delta_a = effect(obs_a, next_obs[first, env])
    delta_b = effect(obs_b, next_obs[second, env])
    # An observably identical rival cannot tell us whether the pairing was swapped.
    valid = (count > 0) & jnp.any(delta_a != delta_b, axis=-1)
    return TransitionPairs(obs_a, obs_b, actions[first, env], delta_a, delta_b,
                           valid.astype(jnp.float32))


def initialize_head(params, key):
    layers = params['params']
    obs_dim, width = layers['Dense_0']['kernel'].shape
    n_actions = layers['Dense_3']['bias'].size
    state_key, action_key, effect_key = jax.random.split(key, 3)
    latent = 64
    head = {
        'state': jax.random.normal(state_key, (2 * width, latent)) / jnp.sqrt(2 * width),
        'action_gate': jax.random.normal(action_key, (n_actions, latent)) * 0.5,
        'effect': jax.random.normal(effect_key, (obs_dim - 1, latent)) / jnp.sqrt(latent),
    }
    return dict(params, params=dict(layers, TransitionContrast=head))


def margins(params, batch):
    """Return real minus swapped scores for each source. No candidate-order feature."""
    layers = params['params']
    head = layers['TransitionContrast']
    policy = ActorCritic(layers['Dense_3']['bias'].size, layers['Dense_0']['bias'].size)
    obs = jnp.stack((batch.obs_a, batch.obs_b), axis=1)
    actor, critic = policy.apply(params, obs, return_features=True)
    state = jnp.concatenate((actor, critic), axis=-1) @ head['state']
    gate = 1 + jnp.tanh(head['action_gate'][batch.action])
    query = jnp.tanh(state) * gate[:, None, :]

    # Keep magnitude information while limiting the score of a full screen shift.
    # log1p(r)/r is strictly positive and preserves distinct nonzero magnitudes.
    def compress(delta):
        delta = delta.astype(head['effect'].dtype)
        norm = jnp.linalg.norm(delta, axis=-1, keepdims=True)
        return delta * (jnp.log1p(norm) / jnp.maximum(norm, 1e-8))

    difference = (compress(batch.delta_a) - compress(batch.delta_b)) @ head['effect']
    return (jnp.sum(query[:, 0] * difference, axis=-1),
            -jnp.sum(query[:, 1] * difference, axis=-1))


def loss_metrics(params, batch):
    """Symmetric two-candidate ranking loss and accuracy, with half credit for ties."""
    margin_a, margin_b = margins(params, batch)
    loss = 0.5 * (jax.nn.softplus(-margin_a) + jax.nn.softplus(-margin_b))
    accuracy = 0.5 + 0.25 * (jnp.sign(margin_a) + jnp.sign(margin_b))
    denom = jnp.maximum(1., batch.valid.sum())
    return (jnp.sum(loss * batch.valid) / denom, jnp.sum(accuracy * batch.valid) / denom)
