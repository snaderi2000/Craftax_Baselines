"""Learn which replay transitions reduce prediction loss on fresh data."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import optax

from models.clean_search import ACTIONS, GROUP_NAMES, surprise_groups, transition_losses

_HIDDEN = 32
_OPT = optax.chain(optax.clip_by_global_norm(1.), optax.adam(0.002))


class MetaState(NamedTuple):
    params: dict
    opt_state: tuple
    step: jax.Array


def init_meta(key):
    # Start with the same ranking as standard surprise. The skip coefficient
    # and nonlinear residual are both trainable.
    params = dict(
        skip=jnp.array(.5, jnp.float32),
        kernel=jax.random.normal(key, (ACTIONS + len(GROUP_NAMES), _HIDDEN)) * .3,
        bias=jnp.zeros(_HIDDEN),
        readout=jnp.zeros(_HIDDEN),
    )
    return MetaState(params, _OPT.init(params), jnp.array(0, jnp.int32))


def _standardize(x):
    centered = x - x.mean(axis=0)
    return centered * jax.lax.rsqrt(jnp.mean(centered ** 2, axis=0) + 1.e-6)


def _logits(params, actions, errors):
    features = jnp.concatenate([jax.nn.one_hot(actions, ACTIONS),
                                _standardize(jnp.log1p(errors))], axis=-1)
    hidden = jnp.tanh(features @ params['kernel'] + params['bias'])
    scores = params['skip'] * _standardize(errors.sum(-1)) + hidden @ params['readout']
    return 4. * jnp.tanh(scores / 4.)


def select_meta(state, actions, errors, k):
    """Hard selection for the actual fit. k is static under JIT."""
    return jax.lax.top_k(_logits(state.params, actions, errors), k)[1]


def update_meta(state, params, pool, probe, forward):
    """Update only the scorer. The caller keeps probe lanes out of replay.

    For virtual SGD with softmax weights w, probe loss changes to first
    order by -lr * sum_i w_i <grad L_i, grad L_probe>. One JVP computes
    these alignments without storing a world gradient for every example.
    """
    def probe_loss(p):
        return transition_losses(forward(p, probe), probe)[0]

    def pool_losses(p):
        out = forward(p, pool)
        per_item = jax.vmap(lambda o, b: transition_losses(o, b)[0])(out, pool)
        return per_item, surprise_groups(out, pool)

    direction = jax.grad(probe_loss)(params)
    _, alignment, errors = jax.jvp(pool_losses, (params,), (direction,), has_aux=True)
    utility = jax.lax.stop_gradient(_standardize(alignment))

    def objective(scorer):
        logits = _logits(scorer, pool['action'], errors)
        weights = jax.nn.softmax(logits)
        # A small entropy bonus limits collapse onto a single candidate.
        return jnp.sum(weights * (.05 * jax.nn.log_softmax(logits) - utility))

    grads = jax.grad(objective)(state.params)
    updates, opt_state = _OPT.update(grads, state.opt_state, state.params)
    return MetaState(optax.apply_updates(state.params, updates), opt_state, state.step + 1)
