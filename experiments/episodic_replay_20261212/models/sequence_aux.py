"""Predict future event occurrence from the final GRU state of a real prefix.

Replay provides supervised targets only. It never supplies policy actions,
advantages, old logits or observations from beyond the prediction boundary.
"""

import jax
import jax.numpy as jnp
import optax
from flax.training.train_state import TrainState


HORIZONS = (16, 64, 256, 1024)
EVENTS = 64
MAX_SHARED_LR = 0.01


def _readout(params, memory):
    logits = memory @ params["kernel"] + params["bias"]
    return logits.reshape(memory.shape[0], len(HORIZONS), EVENTS)


def init_aux(key, width=256):
    """A separate, Flax-serializable linear head and its own Adam moments."""
    outputs = len(HORIZONS) * EVENTS
    params = {
        "kernel": jax.random.normal(key, (width, outputs), dtype=jnp.float32) / width**0.5,
        "bias": jnp.zeros((outputs,), jnp.float32),
    }
    return TrainState.create(
        apply_fn=_readout, params=params,
        tx=optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3)),
    )


def _predict(policy, params, aux, head, batch):
    obs, reset = batch["obs"], batch["reset"]
    if obs.ndim != 3 or reset.shape != obs.shape[:2]:
        raise ValueError("Expected batch-major observations and matching resets")
    initial = jnp.zeros((obs.shape[0], head["kernel"].shape[0]), jnp.float32)
    inputs = (obs.swapaxes(0, 1), reset.swapaxes(0, 1))
    _, _, _, memory = policy.apply_fn(params, initial, inputs, return_memory=True)
    return aux.apply_fn(head, memory[-1])


def _metrics(logits, batch):
    """Give observed horizons equal weight, then balance positives and negatives.

    A horizon with only one class uses that class alone. Count is the number
    of observed (prefix, horizon) pairs. Brier is the ordinary unweighted
    score over all their events. Balanced training can affect calibration.
    """
    mask, labels = batch["mask"], batch["labels"]
    if labels.shape != logits.shape or mask.shape != logits.shape[:2]:
        raise ValueError("Expected labels [batch,4,64] and mask [batch,4]")
    included = mask[..., None]
    labels = jnp.where(included, labels, 0.0)
    bce = optax.sigmoid_binary_cross_entropy(logits, labels)
    positive = included & (labels > 0.5)
    negative = included & ~positive

    def per_class(selected):
        n = selected.sum(axis=(0, 2))
        total = jnp.where(selected, bce, 0.0).sum(axis=(0, 2))
        return total / jnp.maximum(n, 1), (n > 0).astype(jnp.float32)

    pos_loss, has_pos = per_class(positive)
    neg_loss, has_neg = per_class(negative)
    by_horizon = (pos_loss + neg_loss) / jnp.maximum(has_pos + has_neg, 1.0)
    loss = by_horizon.sum() / jnp.maximum(mask.any(axis=0).sum(), 1)
    count = mask.sum()
    squared_error = (jax.nn.sigmoid(logits) - labels) ** 2
    brier = jnp.where(included, squared_error, 0.0).sum() / jnp.maximum(EVENTS * count, 1)
    return {"loss": loss, "count": count, "brier": brier}


@jax.jit
def eval_aux(policy, aux, batch):
    """Return scalar scores and [batch, horizon, event] sigmoid predictions."""
    logits = _predict(policy, policy.params, aux, aux.params, batch)
    return {**_metrics(logits, batch), "prob": jax.nn.sigmoid(logits)}


@jax.jit
def update_aux(policy, aux, batch, lr):
    """Update the readout and take a bounded SGD step through the shared GRU.

    The policy/value heads lie downstream of the memory and receive zero
    gradient. Bypass the PPO optimizer so its moments and clock stay intact.
    A zero shared learning rate trains just the readout.
    """
    def objective(params, head):
        metrics = _metrics(_predict(policy, params, aux, head, batch), batch)
        return metrics["loss"], metrics

    (_, metrics), (shared_grad, head_grad) = jax.value_and_grad(
        objective, argnums=(0, 1), has_aux=True
    )(policy.params, aux.params)
    norm = optax.global_norm(shared_grad)
    valid = ((metrics["count"] > 0) & jnp.isfinite(metrics["loss"])
             & jnp.isfinite(norm) & jnp.isfinite(optax.global_norm(head_grad))
             & jnp.isfinite(lr))

    def step(_):
        rate = jnp.clip(lr, 0.0, MAX_SHARED_LR) / jnp.maximum(1.0, norm)
        updates = jax.tree_util.tree_map(lambda g: -rate * g, shared_grad)
        params = optax.apply_updates(policy.params, updates)
        return policy.replace(params=params), aux.apply_gradients(grads=head_grad)

    policy, aux = jax.lax.cond(valid, step, lambda _: (policy, aux), operand=None)
    return policy, aux, {**metrics, "grad_norm": norm, "applied": valid}
