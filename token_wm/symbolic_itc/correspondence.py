"""Symbolic adaptation of snu-mllab/Identifiable-Token-Correspondence, MIT.
See LICENSE-upstream and README.md for the exact upstream revision.
"""
import jax
import jax.numpy as jnp
from ott.geometry.geometry import Geometry
from ott.solvers import linear


def rotate_half(tensor):
    """Rotates half the hidden dims of the input."""
    rotate_half_tensor = jnp.concatenate(
        (-tensor[..., tensor.shape[-1] // 2 :], tensor[..., : tensor.shape[-1] // 2]),
        axis=-1,
    )
    return rotate_half_tensor


def apply_rotary_pos_emb(tensor, sin_pos, cos_pos):
    return (tensor * cos_pos) + (rotate_half(tensor) * sin_pos)


def greedy_single_step(i, output_matrix):
    target = output_matrix.argmax(axis=-2, keepdims=True)
    plan = jnp.zeros_like(output_matrix)
    plan = jnp.put_along_axis(plan, target, 1, axis=-2, inplace=False)

    output_conflict = jnp.where(plan, output_matrix, -jnp.inf)

    source = output_conflict.argmax(axis=-1, keepdims=True)
    plan_win = jnp.zeros_like(output_conflict)
    plan_win = jnp.put_along_axis(plan_win, source, 1, axis=-1, inplace=False)
    plan_win = plan * plan_win
    plan_lose = plan * (1 - plan_win)
    output_matrix = jnp.where(plan_lose, -jnp.inf, output_matrix)
    return output_matrix

def greedy_argmax(output_matrix, tokens_per_block):
    output_matrix = jax.lax.fori_loop(
        0, tokens_per_block, greedy_single_step, output_matrix
    )
    return output_matrix.argmax(axis=0)

def single_sinkhorn(cost_matrix, L, sinkhorn_epsilon, tokens_per_block):
    geom = Geometry(
        cost_matrix=cost_matrix,
        epsilon=sinkhorn_epsilon,
        relative_epsilon="std",
    )
    output = linear.solve(geom)
    return (
        greedy_argmax(output.matrix.at[:, L:].set(0), tokens_per_block),
        output.matrix,
    )


def decode_grid(previous, logits, proposal, done, height=7, width=9):
    """Batched 2L×2L transport, acting on the interior of a symbolic grid."""
    length = height * width
    if previous.shape != proposal.shape or previous.shape[-1] != length:
        raise ValueError("Grid tokens must match the decoder dimensions")
    y, x = jnp.divmod(jnp.arange(length), width)
    distance = (x[:, None] - x) ** 2 + (y[:, None] - y) ** 2
    distance = jnp.where(distance > 4.1, 100, distance)
    interior = (x > 0) & (x < width - 1) & (y > 0) & (y < height - 1)

    def assign(old, scores, proposed):
        prob = jax.nn.softmax(scores, axis=-1)
        copy_cost = 0.6 * distance - prob[:, old].T - 0.3
        new_cost = -jnp.take_along_axis(prob, proposed[:, None], axis=-1)[:, 0]
        generate_cost = jnp.where(jnp.eye(length, dtype=bool), new_cost, 100.)
        dummy = jnp.zeros_like(copy_cost)
        cost = jnp.block([[copy_cost, dummy], [generate_cost, dummy]])
        source, _ = single_sinkhorn(cost, length, 1e-5, length + 1)
        source = source[:length]
        return jnp.where(interior & (source < length), old[jnp.minimum(source, length-1)], proposed)

    adjusted = jax.vmap(assign)(previous, logits, proposal)
    return jnp.where(done[:, None], proposal, adjusted)
