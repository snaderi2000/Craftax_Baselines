"""Matched one-action interventions in a real Craftax Classic symbolic world.

The fixture controls the facing tile, position, and inventory. Both the input
and target returned to the learner are decoded from the public observations.
There is no hand-written rule for when a mining interaction succeeds.
"""

from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Action, BlockType
from craftax.craftax_env import make_craftax_env_from_name


# Order from render_craftax_symbolic. The learning code uses the numeric slots.
INVENTORY_FIELDS = ("wood", "stone", "coal", "iron", "diamond", "sapling",
                    "wood_pickaxe", "stone_pickaxe", "iron_pickaxe",
                    "wood_sword", "stone_sword", "iron_sword")
OFFSETS = ((0, -1), (0, 1), (-1, 0), (1, 0))
CHUNK_SIZE = 32


@dataclass(frozen=True)
class EncounterBatch:
    inventory: np.ndarray
    front: np.ndarray
    next_inventory: np.ndarray
    next_front: np.ndarray
    actions: np.ndarray


@lru_cache(maxsize=1)
def _environment():
    return make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)


@lru_cache(maxsize=8)
def _reset(world_seed):
    env = _environment()
    reset_key, step_key = jax.random.split(jax.random.PRNGKey(world_seed))
    _, state = env.reset(reset_key, env.default_params)
    # Keep a full local camera view at every pose, exercising all four facings.
    pose_rng = np.random.default_rng(world_seed)
    position = jnp.asarray([pose_rng.integers(5, size - 5) for size in state.map.shape],
                           dtype=jnp.int32)
    direction = world_seed % 4
    front = position + jnp.asarray(OFFSETS[direction], dtype=jnp.int32)
    state = state.replace(player_position=position, player_direction=jnp.int32(direction + 1),
                          map=state.map.at[position[0], position[1]].set(BlockType.GRASS.value))
    return state, front, step_key


def _read(observation):
    view = observation[:1323].reshape(7, 9, 21)
    direction = jnp.argmax(observation[1339:1343])
    offset = jnp.asarray(OFFSETS)[direction]
    front = view[3 + offset[0], 4 + offset[1]]
    counts = jnp.rint(observation[1323:1335] * 10).astype(jnp.int32)
    return counts, jnp.argmax(front[:17]), front[17:].any()


@jax.jit
def _batch_step(base, step_key, inventories):
    env = _environment()

    def one(counts):
        state = base.replace(inventory=base.inventory.replace(**dict(zip(INVENTORY_FIELDS, counts))))
        obs = env.get_obs(state)
        inv, tile, mob = _read(obs)
        next_obs, next_state, _, done, _ = env.step(
            step_key, state, Action.DO.value, env.default_params
        )
        next_inv, next_tile, _ = _read(next_obs)
        healthy = (jnp.rint(obs[1335:1339] * 10) == 9).all() & (obs[1344] == 0)
        stationary = (state.player_position == next_state.player_position).all()
        same_facing = state.player_direction == next_state.player_direction
        valid = healthy & ~mob & ~done & stationary & same_facing
        return inv, tile, next_inv, next_tile, valid

    return jax.vmap(one)(inventories)


def generate_encounters(world_seed: int, tile_id: int, inventories: np.ndarray) -> EncounterBatch:
    """Execute DO once for each inventory, always from the same reset and step key.

    Accepts caller-selected loadouts in renderer order (N by 12). A caller
    scoring inventory gains should keep the target count below capacity. The
    surrounding terrain, pose and randomness depend only on the world seed.
    """
    inventories = np.asarray(inventories)
    if inventories.ndim != 2 or inventories.shape[1] != len(INVENTORY_FIELDS) or len(inventories) == 0:
        raise ValueError("Expected one or more 12-slot inventories")
    if inventories.dtype.kind not in "iub" or np.any((inventories < 0) | (inventories > 9)):
        raise ValueError("Inventory must contain integer counts from zero through nine")
    if not 0 <= int(world_seed) <= np.iinfo(np.uint32).max:
        raise ValueError("World seed must fit a PRNGKey")
    block = BlockType(int(tile_id))
    with jax.default_device(jax.devices("cpu")[0]):
        base, front, step_key = _reset(int(world_seed))
        base = base.replace(map=base.map.at[front[0], front[1]].set(block.value))
        inventories = inventories.astype(np.int32, copy=False)
        chunks = []
        for offset in range(0, len(inventories), CHUNK_SIZE):
            chunk = inventories[offset:offset + CHUNK_SIZE]
            padded = np.pad(chunk, ((0, CHUNK_SIZE - len(chunk)), (0, 0)), mode="edge")
            raw = _batch_step(base, step_key, jnp.asarray(padded))
            chunks.append(tuple(np.asarray(field)[:len(chunk)] for field in raw))
    inv, tile, next_inv, next_tile, valid = (np.concatenate(parts) for parts in zip(*chunks))
    if not (np.array_equal(inv, inventories) and (tile == block.value).all() and valid.all()):
        raise AssertionError("Observation, pose, mob, vitals, or episode-boundary mismatch")
    return EncounterBatch(inv, tile, next_inv, next_tile, np.full(len(inv), Action.DO.value, dtype=np.int32))
