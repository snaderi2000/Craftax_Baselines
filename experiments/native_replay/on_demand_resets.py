"""Ordinary native replay resets, one independent world per finished lane.

Adapted from sparse_resets.py at 4779f84. This single-device version has no
eight-lane padding, duplicate worlds, dense fallback, or per-step reset bank.
"""
from functools import partial

import jax
import jax.numpy as jnp
from jax.custom_batching import custom_vmap

from wrappers import BatchEnvWrapper, AutoResetEnvWrapper


@custom_vmap
def _one_batch(done, keys):
    return done, keys


@_one_batch.def_vmap
def _reject_outer_vmap(axis_size, in_batched, done, keys):
    raise ValueError('OnDemandResetBatch needs one unbatched trainer per device')


class OnDemandResetBatch(BatchEnvWrapper):
    """Replaces BatchEnvWrapper(AutoResetEnvWrapper(env), n) for a single trainer."""

    def __init__(self, env, num_envs):
        if isinstance(env, AutoResetEnvWrapper):
            raise ValueError('Pass the environment before AutoResetEnvWrapper')
        if num_envs <= 0 or str(jax.config.jax_default_prng_impl) != 'threefry2x32':
            raise ValueError('Requires positive batch size and standard Threefry keys')
        super().__init__(env, num_envs)

    @partial(jax.jit, static_argnums=(0, 4))
    def step(self, rng, state, action, params=None):
        # Preserve both splits of the original batch and per-lane wrappers.
        keys = jax.random.split(jax.random.split(rng)[1], self.num_envs)
        split = jax.vmap(jax.random.split)(keys)
        obs, nxt, reward, done, info = self.step_fn(split[:, 1], state, action, params)
        done, remaining = _one_batch(done, split[:, 0])
        # Only indices are padded. The dynamic loop never visits a padded index.
        indices = jnp.nonzero(done, size=self.num_envs)[0]

        def reset_one(i, carry):
            lane = indices[i]
            key = jax.random.split(remaining[lane])[1]
            new = self.reset_fn(key[None], params)
            def replace(old, fresh):
                return jax.lax.dynamic_update_index_in_dim(old, fresh[0], lane, axis=0)
            return jax.tree_util.tree_map(replace, carry, new)

        obs, nxt = jax.lax.fori_loop(0, done.sum(dtype=jnp.int32), reset_one, (obs, nxt))
        # Reward, completion flags, logs and the replay target are all pre-reset.
        return obs, nxt, reward, done, info
