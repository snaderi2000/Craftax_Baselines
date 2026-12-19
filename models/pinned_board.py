"""An optional world-coordinate waypoint for the 17-action frozen-board policy."""
import json
from pathlib import Path

import distrax
from flax import linen as nn, serialization
import jax.numpy as jnp

from symbolic_map_memory import GLOBAL_MAP_SIZE, PLAYER_BIT, PLAYER_FEATURES

# Walkable Classic terrain IDs in the observed board (zero is unknown).
WALKABLE_IDS = (3, 7, 8, 14)


def waypoint_features(obs, pin):
    """Read observed board cells relative to the player and to a fixed (row, col) pin."""
    side = GLOBAL_MAP_SIZE
    board = obs[..., :-PLAYER_FEATURES].reshape((*obs.shape[:-1], side * side, 3))
    occupancy = board[..., 2].astype(jnp.int32)
    player = jnp.argmax(occupancy & PLAYER_BIT, axis=-1)
    pos = jnp.stack((player // side, player % side), axis=-1)
    delta = pin - pos
    axis = jnp.arange(-5, 6)
    offsets = jnp.stack(jnp.meshgrid(axis, axis, indexing='ij'), axis=-1).reshape(-1, 2)
    rows, cols = jnp.moveaxis(pos[..., None, :] + offsets, -1, 0)
    inside = (rows >= 0) & (rows < side) & (cols >= 0) & (cols < side)
    cells = jnp.take_along_axis(board, (rows * side + cols).clip(0, side**2-1)[..., None], axis=-2)
    walkable = jnp.isin(cells[..., 0], jnp.array(WALKABLE_IDS)) & inside
    occupied = ((cells[..., 2].astype(jnp.int32) & 15) > 0) & inside
    # Sample remembered terrain along the corridor between the player and pin.
    progress = jnp.linspace(0., 1., 12)
    normal = jnp.stack((-delta[..., 1], delta[..., 0]), -1) / jnp.maximum(
        1., jnp.linalg.norm(delta.astype(jnp.float32), axis=-1, keepdims=True))
    centerline = pos[..., None, :] + progress[:, None] * delta[..., None, :]
    corridor = jnp.rint(centerline[..., :, None, :] + normal[..., None, None, :]
                        * jnp.arange(-4, 5)[:, None]).astype(jnp.int32)
    corridor = corridor.reshape((*pos.shape[:-1], -1, 2))
    inside_board = ((corridor >= 0) & (corridor < side)).all(-1)
    indices = (corridor[..., 0] * side + corridor[..., 1]).clip(0, side**2-1)
    terrain = jnp.take_along_axis(board[..., 0], indices, axis=-1)
    known = (terrain > 0) & inside_board
    route_ground = jnp.isin(terrain, jnp.array(WALKABLE_IDS)) & known
    return jnp.concatenate((walkable, occupied, known, route_ground, delta / jnp.maximum(1, abs(delta).sum(-1, keepdims=True)),
                            delta / 32., obs[..., -PLAYER_FEATURES:]), axis=-1)


class WaypointAdjustment(nn.Module):
    @nn.compact
    def __call__(self, context, logits, value):
        x = jnp.concatenate((context, jnp.clip(logits, -20, 20), value[..., None]), axis=-1)
        x = nn.relu(nn.Dense(128)(x))
        x = nn.relu(nn.Dense(128)(x))
        return nn.Dense(18, kernel_init=nn.initializers.zeros)(x)


class PinnedBoardPolicy:
    """params are the original 'base' and a small 'waypoint' parameter tree."""
    def __init__(self, base):
        self.base = base
        self.adjustment = WaypointAdjustment()

    def prepare(self, base_params, obs, pin):
        pin = jnp.broadcast_to(jnp.asarray(pin, dtype=jnp.int32), (*obs.shape[:-1], 2))
        pi, value = self.base.apply(base_params, obs)
        enabled = ((pin >= 0) & (pin < GLOBAL_MAP_SIZE)).all(-1)
        return waypoint_features(obs, pin), pi.logits, value, enabled

    def read(self, params, context, logits, value, active):
        change = self.adjustment.apply(params, context, logits, value)
        change = jnp.where(active[..., None], change, 0.)
        return distrax.Categorical(logits=logits + change[..., :17]), value + change[..., 17]

    def apply(self, params, obs, pin=None):
        if pin is None:
            return self.base.apply(params['base'], obs)
        return self.read(params['waypoint'], *self.prepare(params['base'], obs, pin))

    def load(self, base_params, waypoint_checkpoint):
        return {'base': base_params,
                'waypoint': serialization.msgpack_restore(Path(waypoint_checkpoint).read_bytes())}

    @classmethod
    def from_pilot(cls, directory):
        """Load (policy, params) for apply(params, board_observation, pin=(row, col))."""
        import orbax.checkpoint as ocp
        from models.actor_critic_map_mlp import map_mlp_network

        directory = Path(directory)
        cfg = json.loads((directory / 'inference_config.json').read_text())
        checkpoint = Path(json.loads((directory / 'results.json').read_text())['source'])
        payload = checkpoint / 'default' if (checkpoint / 'default').is_dir() else checkpoint
        base = ocp.PyTreeCheckpointer().restore(str(payload.resolve()))['params']
        policy = cls(map_mlp_network(cfg))
        return policy, policy.load(base, directory / 'waypoint.msgpack')
