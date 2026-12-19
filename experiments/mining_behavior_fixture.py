"""Staged, paired Craftax Classic round trips using the public motion observation."""
from dataclasses import dataclass
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Action, BlockType
from craftax.craftax_env import make_craftax_env_from_name

from symbolic_motion_inputs import ClassicMotionInputWrapper


_FACINGS = ((0, -1), (0, 1), (-1, 0), (1, 0))
MOVE_ACTIONS = dict(zip(_FACINGS, (Action.LEFT.value, Action.RIGHT.value,
                                   Action.UP.value, Action.DOWN.value)))


@dataclass(frozen=True)
class Observation:
    terrain: np.ndarray
    inventory: np.ndarray
    facing: tuple
    displacement: tuple


def read_observation(obs):
    raw = np.asarray(obs)
    if raw.shape != (1364,):
        raise ValueError("Expected a Classic symbolic observation with motion inputs")
    view = raw[:1323].reshape(7, 9, 21)
    terrain = view[:, :, :17].argmax(axis=2)
    counts = np.rint(raw[1323:1335] * 10).astype(np.int32)
    facing = _FACINGS[int(raw[1339:1343].argmax())]
    dx, dy = raw[-2:].astype(np.int32)
    return Observation(terrain, counts, facing, (int(dy), int(dx)))


decode = read_observation


@lru_cache(maxsize=1)
def _environment():
    base = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
    params = base.default_params.replace(spawn_cow_chance=0., spawn_zombie_base_chance=0.,
                                         spawn_zombie_night_chance=0., spawn_skeleton_chance=0.)
    return base, ClassicMotionInputWrapper(base), params


@lru_cache(maxsize=64)
def _world(seed, material):
    """Place a grass walkway and two stations in a local water patch."""
    base, _, params = _environment()
    reset_key, episode_key = jax.random.split(jax.random.PRNGKey(seed))
    _, state = base.reset(reset_key, params)
    rng = np.random.default_rng(seed)
    origin = np.array([rng.integers(11, n - 11) for n in state.map.shape])
    forward = np.array(_FACINGS[seed % 4])
    side = np.array((forward[1], -forward[0])) * (-1 if (seed // 4) % 2 else 1)
    # The work stance is barely in the initial camera viewport. At that
    # stance the ore is one tile beyond the viewport in the other direction.
    length = 3 if forward[0] else 4
    bend = 2 + (seed // 8) % 2
    path = ([(0, j) for j in range(bend + 1)]
            + [(i, bend) for i in range(1, length + 1)]
            + [(length, j) for j in range(bend - 1, 0, -1)])
    row, col = origin
    terrain = state.map.at[row-9:row+10, col-9:col+10].set(BlockType.WATER.value)
    path_positions = np.array([origin + i * forward + j * side for i, j in path])
    terrain = terrain.at[path_positions[:, 0], path_positions[:, 1]].set(BlockType.GRASS.value)
    table = origin + length * forward
    furnace = origin + (length - 1) * forward + side
    ore = origin - forward
    tile = {"stone": BlockType.STONE, "diamond": BlockType.DIAMOND}[material]
    terrain = terrain.at[tuple(table)].set(BlockType.CRAFTING_TABLE.value)
    terrain = terrain.at[tuple(furnace)].set(BlockType.FURNACE.value)
    terrain = terrain.at[tuple(ore)].set(tile.value)
    direction = MOVE_ACTIONS[tuple(-forward)]
    state = state.replace(map=terrain, player_direction=jnp.int32(direction),
                          player_position=jnp.asarray(origin, dtype=jnp.int32))
    return state, episode_key


class MiningEpisode:
    """Step the real simulator; the controller's only input is the public obs."""

    def __init__(self, seed, material, *, equipped=False, supplies=True, extra_wood=0):
        if not isinstance(extra_wood, (int, np.integer)) or not 0 <= extra_wood <= 9 - int(supplies):
            raise ValueError("Initial wood count must fit the inventory")
        with jax.default_device(jax.devices("cpu")[0]):
            base, self._env, self._params = _environment()
            state, self._key = _world(int(seed), material)
            items = {}
            if supplies:
                items["wood"] = 1
                if material == "diamond":
                    items.update(stone=1, coal=1, iron=1)
            if equipped:
                items["wood_pickaxe" if material == "stone" else "iron_pickaxe"] = 1
            if extra_wood:
                items["wood"] = items.get("wood", 0) + extra_wood
            state = state.replace(inventory=state.inventory.replace(**items))
            raw, self._state = self._env.initialize(base.get_obs(state), state)
            self.obs = np.asarray(raw)
        self.done = False

    def step(self, action):
        if self.done:
            raise ValueError("This episode has ended")
        with jax.default_device(jax.devices("cpu")[0]):
            self._key, key = jax.random.split(self._key)
            raw, self._state, _, done, _ = self._env.step(
                key, self._state, jnp.int32(action), self._params
            )
            self.obs = np.asarray(raw)
            self.done = bool(done)
        return self.obs, self.done
