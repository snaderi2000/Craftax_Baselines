"""Prioritize factual outcomes using the current branch transformer's predictions."""
import jax
import jax.numpy as jnp
import optax

from models.all_action_search import MOTION, shifted


def grid_surprise(logits, previous, observed, motion_probability):
    """NLL of the actual IDs, including both explicit-ID and valid copy paths."""
    # A copy refers to a different source cell for each possible displacement.
    batch_size = logits.shape[0]
    motions = jnp.broadcast_to(jnp.arange(len(MOTION)), (batch_size, len(MOTION)))
    source, inside = shifted(previous, motions)
    matches = inside & (source == observed[:, None, :])
    p = jax.nn.softmax(logits, axis=-1)
    observed_ix = observed[..., None].astype(jnp.int32)
    direct = jnp.take_along_axis(p[..., :-1], observed_ix, axis=-1)[..., 0]
    copy = p[..., -1]
    # On newly exposed edges the decoder can emit only an explicit ID.
    direct_only = jnp.take_along_axis(
        jax.nn.softmax(logits[..., :-1], axis=-1), observed_ix, axis=-1)[..., 0]
    conditional = jnp.where(inside, direct[:, None] + matches * copy[:, None],
                            direct_only[:, None])
    actual_probability = (motion_probability[..., None] * conditional).sum(axis=1)
    return -jnp.log(jnp.maximum(actual_probability, 1e-12))


def prediction_surprise(out, batch):
    """One score per actual action, without achievement labels or change keys."""
    ce = optax.softmax_cross_entropy_with_integer_labels
    player = batch['player']
    motion_id = (batch['delta'][:, None] == MOTION).all(-1).argmax(-1)
    motion_p = jax.nn.softmax(out['motion'], axis=-1)
    fields = []
    for name in ('terrain', 'mob'):
        errors = grid_surprise(out[name], batch['root_'+name][:, -1], batch[name], motion_p)
        # Four cells can register a local surprise without averaging across the whole map.
        total = jnp.zeros(errors.shape[0], errors.dtype)
        for _ in range(4):
            strongest = errors.argmax(-1)
            total += errors.max(-1)
            errors = jnp.where(jnp.arange(errors.shape[-1]) == strongest[:, None], -jnp.inf, errors)
        fields.append(total / 4)
    counts = jnp.rint(10 * player[:, :16]).astype(jnp.int32)
    fields.extend([
        ce(out['counts'], counts).max(-1),
        ce(out['motion'], motion_id),
        ce(out['facing'], player[:, 16:20].argmax(-1)),
        optax.sigmoid_binary_cross_entropy(out['sleep'], player[:, 21]),
        optax.sigmoid_binary_cross_entropy(out['done'], batch['done']),
        jnp.abs(out['reward'] - batch['reward']),
        jnp.abs(out['light'] - player[:, 20]),
    ])
    return jnp.stack(fields).sum(axis=0)


def select_surprising(params, apply_fn, batch, uniform, targeted, score_sharding=None):
    from experiments.train_branch_transformer import unpack
    candidates = jax.tree_util.tree_map(lambda x: x[uniform:], batch)
    outputs = apply_fn(params, unpack(candidates))
    outputs = jax.tree_util.tree_map(lambda x: x[jnp.arange(len(x)), candidates['action']], outputs)
    scores = prediction_surprise(outputs, candidates)
    if score_sharding is not None:
        # Rank the small vector globally while keeping model inference data-parallel.
        scores = jax.lax.with_sharding_constraint(scores, score_sharding)
    # Candidate pools are small. Count larger scores, breaking ties by draw order.
    # This produces exact global ranks using reductions on all supported backends.
    order = jnp.arange(scores.size)
    larger = scores[None, :] > scores[:, None]
    tied_earlier = (scores[None, :] == scores[:, None]) & (order[None, :] < order[:, None])
    rank = (larger | tied_earlier).sum(-1)
    top = (rank[None, :] == jnp.arange(targeted)[:, None]).argmax(-1)
    top_scores = scores[top]
    indices = jnp.concatenate((jnp.arange(uniform), uniform + top))
    selected = jax.tree_util.tree_map(lambda x: x[indices], batch)
    moving = (candidates['action'] >= 1) & (candidates['action'] <= 4)
    stats = dict(candidate_score=scores.mean(), selected_score=top_scores.mean(),
                 candidate_movement=moving.mean(), selected_movement=moving[top].mean(),
                 candidate_reward=(candidates['reward'] != 0).mean(),
                 selected_reward=(candidates['reward'][top] != 0).mean())
    return selected, stats
