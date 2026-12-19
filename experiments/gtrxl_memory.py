"""One GTrXL layer with relative attention for recurrent Craftax PPO.

Features and outputs are time-major. The carry has batch-major leaves so PPO
can shuffle environments while retaining their initial memory. As in
Transformer-XL, the prefix from the preceding segment is detached. Projected
keys and values are cached so acting only projects each new token once.
"""

from typing import NamedTuple

import flax.linen as nn
import jax
import jax.numpy as jnp


class AttentionCache(NamedTuple):
    keys: jax.Array
    values: jax.Array
    length: jax.Array


def initial_cache(batch_size, width=96, memory_length=64):
    if width < 1 or memory_length < 1:
        raise ValueError("width and memory_length must both be positive")
    shape = (batch_size, memory_length, width)
    return AttentionCache(jnp.zeros(shape, jnp.float32),
                          jnp.zeros(shape, jnp.float32),
                          jnp.zeros(batch_size, jnp.int32))


class GRUGate(nn.Module):
    """GTrXL residual gate, initialized to favor the identity path."""

    @nn.compact
    def __call__(self, previous, update):
        width = previous.shape[-1]
        x_reset, x_mix = jnp.split(
            nn.Dense(2 * width, use_bias=False, name="from_previous")(previous), 2, -1)
        y_reset, y_mix, y_candidate = jnp.split(
            nn.Dense(3 * width, use_bias=False, name="from_update")(update), 3, -1)
        reset = jax.nn.sigmoid(x_reset + y_reset)
        identity_bias = self.param("identity_bias", nn.initializers.constant(2.0), (width,))
        mix = jax.nn.sigmoid(x_mix + y_mix - identity_bias)
        x_candidate = nn.Dense(width, use_bias=False, name="candidate")(reset * previous)
        candidate = jnp.tanh(x_candidate + y_candidate)
        return previous + mix * (candidate - previous)


def _relative_positions(memory_length, width):
    frequencies = 10000.0 ** (-jnp.arange(0, width, 2, dtype=jnp.float32) / width)
    angles = jnp.arange(memory_length + 1, dtype=jnp.float32)[:, None] * frequencies
    return jnp.stack((jnp.sin(angles), jnp.cos(angles)), axis=-1).reshape(
        memory_length + 1, -1)[:, :width]


class GTrXLMemory(nn.Module):
    """One pre-normalized Transformer-XL layer with two gated residual paths.

    Each query can see its current observation and up to `memory_length`
    preceding observations from its own episode. `resets[t, b]` starts a new
    episode before that observation. `erase_history` masks all earlier tokens,
    including previous tokens inside the same call, for causal evaluation.
    """

    width: int = 96
    heads: int = 4
    memory_length: int = 64

    @nn.compact
    def __call__(self, cache, features, resets, erase_history=False):
        steps, batch, _ = features.shape
        width, memory = self.width, self.memory_length
        if self.heads < 1 or width < 1 or width % self.heads or memory < 1:
            raise ValueError("width must be divisible by heads and memory_length must be positive")
        if steps < 1 or resets.shape != (steps, batch):
            raise ValueError("expected nonempty time-major features and matching [time, batch] resets")
        expected = (batch, memory, width)
        if cache.keys.shape != expected or cache.values.shape != expected or cache.length.shape != (batch,):
            raise ValueError("cache shape must match batch, memory_length and width")

        depth = width // self.heads
        x = nn.Dense(width, name="input_projection")(features.swapaxes(0, 1))
        norm = nn.LayerNorm(name="attention_norm")(x)
        q, k, v = jnp.split(nn.Dense(3 * width, use_bias=False, name="qkv")(norm), 3, axis=-1)
        keys = jnp.concatenate((jax.lax.stop_gradient(cache.keys), k), axis=1)
        values = jnp.concatenate((jax.lax.stop_gradient(cache.values), v), axis=1)
        queries = q.reshape(batch, steps, self.heads, depth)
        head_keys = keys.reshape(batch, memory + steps, self.heads, depth)
        head_values = values.reshape(batch, memory + steps, self.heads, depth)

        content_bias = self.param("content_bias", nn.initializers.zeros, (self.heads, depth))
        position_bias = self.param("position_bias", nn.initializers.zeros, (self.heads, depth))
        content_scores = jnp.einsum("bthd,bkhd->bhtk", queries + content_bias, head_keys)
        relative = nn.Dense(width, use_bias=False, name="relative_projection")(
            _relative_positions(memory, width)).reshape(memory + 1, self.heads, depth)
        scores_by_distance = jnp.einsum("bthd,rhd->bhtr", queries + position_bias, relative)
        distance = memory + jnp.arange(steps)[:, None] - jnp.arange(memory + steps)[None, :]
        relative_scores = jnp.take_along_axis(
            scores_by_distance, jnp.clip(distance, 0, memory)[None, None, :, :], axis=-1)

        episodes = jnp.cumsum(resets.T.astype(jnp.int32), axis=1)
        all_episodes = jnp.concatenate((jnp.zeros((batch, memory), jnp.int32), episodes), axis=1)
        prefix_valid = jnp.arange(memory)[None, :] >= memory - cache.length[:, None]
        valid = jnp.concatenate((prefix_valid, jnp.ones((batch, steps), bool)), axis=1)
        causal = (distance >= 0) & (distance <= memory) & (~jnp.asarray(erase_history) | (distance == 0))
        attend = causal[None] & valid[:, None, :] & (episodes[:, :, None] == all_episodes[:, None, :])
        scores = (content_scores + relative_scores) * (depth ** -0.5)
        weights = jax.nn.softmax(jnp.where(attend[:, None], scores, -jnp.inf), axis=-1)
        attended = jnp.einsum("bhtk,bkhd->bthd", weights, head_values).reshape(batch, steps, width)
        attention = nn.Dense(width, use_bias=False, name="attention_output")(attended)
        x = GRUGate(name="attention_gate")(x, nn.relu(attention))
        ff = nn.LayerNorm(name="ff_norm")(x)
        ff = nn.relu(nn.Dense(4 * width, name="ff_expand")(ff))
        ff = nn.Dense(width, name="ff_contract")(ff)
        x = GRUGate(name="ff_gate")(x, nn.relu(ff))

        # Unused prefix entries may contain a previous episode; length masks
        # them on every read, including at the start of the next PPO rollout.
        tail_valid = valid[:, -memory:] & (all_episodes[:, -memory:] == episodes[:, -1:])
        new_cache = AttentionCache(keys[:, -memory:], values[:, -memory:], tail_valid.sum(axis=1))
        return new_cache, x.swapaxes(0, 1)
