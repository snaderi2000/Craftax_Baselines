"""Per-weight IDBD for a neural PPO loss. This is an adaptation, not Oak Lab's unpublished update.

We differentiate the weight update with respect to its local log rate, using a
positive diagonal curvature approximation (categorical Fisher + value GGN).
RMS scaling and the scheduled base rate are treated as external, and the global
gradient clipping factor is held fixed in the trace derivative.
"""
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax


class IDBDState(NamedTuple):
    count: object
    log_gain: object
    trace: object
    grad_square: object
    meta_scale: object


def curvature_probe(network, params, hidden, obs, done, key, value_coef):
    """Single unbiased diagonal probe of the policy Fisher plus value curvature."""
    action_key, sign_key = jax.random.split(key)

    def probe(weights):
        _, policy, value = network.apply(weights, hidden, (obs, done))
        actions = jax.lax.stop_gradient(policy.sample(seed=action_key))
        signs = jax.random.rademacher(sign_key, value.shape, dtype=value.dtype)
        return (policy.log_prob(actions) + math.sqrt(value_coef) * value * signs).sum() / math.sqrt(value.size)

    return jax.tree_util.tree_map(jnp.square, jax.grad(probe)(params))


def network_idbd(lr, meta_rate, max_norm):
    tree = jax.tree_util.tree_map

    def init(params):
        zeros = tree(jnp.zeros_like, params)
        return IDBDState(jnp.int32(0), zeros, zeros, zeros, zeros)

    def update(grads, state, params=None, *, curvature):
        clip = jnp.minimum(1., max_norm / jnp.maximum(optax.global_norm(grads), 1e-12))
        g = tree(lambda x: clip * x, grads)
        count = optax.safe_int32_increment(state.count)
        # Positive alignment of the previous parameter displacement with the new descent
        # direction increases the rate. Bound each meta-step and the accumulated gain.
        signal = tree(lambda x, h: -x*h, g, state.trace)
        scale = tree(lambda old, x: jnp.maximum(jnp.abs(x), .99*old), state.meta_scale, signal)
        gain = tree(lambda b, x, v: jnp.clip(b + meta_rate*x/(v+1e-12), -math.log(4.), math.log(4.)),
                    state.log_gain, signal, scale)
        square = tree(lambda old, x: .99*old + .01*jnp.square(x), state.grad_square, g)
        base = lr(state.count) if callable(lr) else lr
        rate = tree(lambda b, v: base*jnp.exp(b)/(jnp.sqrt(v/(1.-.99**count))+1e-5), gain, square)
        delta = tree(lambda a, x: -a*x, rate, g)
        trace = tree(lambda h, a, c, d: h*jnp.maximum(0., 1.-a*clip*c)+d,
                     state.trace, rate, curvature, delta)
        return delta, IDBDState(count, gain, trace, square, scale)

    return optax.GradientTransformationExtraArgs(init, update)


class SuttonState(NamedTuple):
    count: object
    beta: object
    trace: object


def sutton_idbd(initial_alpha, meta_rate, max_norm):
    """AAAI-92 eqs. 3–6 with PPO descent gradient and supplied diagonal curvature.

    For one squared-error example g = -delta*x and c = x*x this recovers
    Sutton exactly when PPO's outer global-norm clip is inactive.
    """
    tree = jax.tree_util.tree_map

    def init(params):
        beta = tree(lambda p: jnp.full_like(p, math.log(initial_alpha)), params)
        return SuttonState(jnp.int32(0), beta, tree(jnp.zeros_like, params))

    def update(grads, state, params=None, *, curvature):
        clip = jnp.minimum(1., max_norm / jnp.maximum(optax.global_norm(grads), 1e-12))
        descent = tree(lambda g: -clip*g, grads)
        beta = tree(lambda b, d, h: b + meta_rate*d*h, state.beta, descent, state.trace)
        alpha = tree(jnp.exp, beta)
        change = tree(lambda a, d: a*d, alpha, descent)
        trace = tree(lambda h, a, c, dw: h*jnp.maximum(0., 1.-a*clip*c) + dw,
                     state.trace, alpha, curvature, change)
        return change, SuttonState(optax.safe_int32_increment(state.count), beta, trace)

    return optax.GradientTransformationExtraArgs(init, update)


def sutton_diagnostics(state, initial_alpha):
    beta = jax.tree_util.tree_leaves(state.beta)
    n = sum(x.size for x in beta)
    return {'training/idbd_log_gain_rms': jnp.sqrt(sum(jnp.square(x-math.log(initial_alpha)).sum() for x in beta)/n),
            'training/idbd_min_alpha': jnp.exp(jnp.stack([x.min() for x in beta]).min()),
            'training/idbd_max_alpha': jnp.exp(jnp.stack([x.max() for x in beta]).max())}


def diagnostics(state):
    leaves = jax.tree_util.tree_leaves(state.log_gain)
    size = sum(x.size for x in leaves)
    return {'training/idbd_log_gain_rms': jnp.sqrt(sum(jnp.square(x).sum() for x in leaves)/size),
            'training/idbd_bound_fraction': sum((jnp.abs(x) >= math.log(4.)-1e-5).sum() for x in leaves)/size}
