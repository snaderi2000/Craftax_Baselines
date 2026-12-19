"""Public-observation action suggestions from a table probed against the full world program.

The fixed goal is to acquire the first diamond. The subgoals are the tools for
stone, iron and diamond, in that order. Goal selection and local navigation are
heuristics. Mining prerequisites, recipes and workstation costs come from the
saved StableHLO program via experiments/extract_ppo_mechanics.py.
"""
from functools import lru_cache
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np


@lru_cache(maxsize=2)
def _rule_arrays(mode):
    rules = json.loads(Path(__file__).with_name("ppo_mechanics_rules.json").read_text())
    mining = sorted(rules["mining"], key=lambda row: row["product"])
    crafts = {row["product"]: row for row in rules["crafts"]}
    stations = sorted(rules["workstations"], key=lambda row: row["tile"])
    if [row["product"] for row in mining] != list(range(5)):
        raise ValueError("Expected wood, stone, coal, iron and diamond mining results")
    # Exchange the roles of each same-material pickaxe and sword while holding
    # all six learned craft recipes fixed. Exactly the same ingredients and
    # workstation combinations are needed in the two plans.
    original = [mining[i]["tool"] for i in (1, 3, 4)]
    wanted = [tool + 3 for tool in original] if mode == "shuffled" else original
    for pick, target in zip(original, wanted):
        if any(crafts[pick][field] != crafts[target][field] for field in ("costs", "stations")):
            raise ValueError("Shuffled tool recipe has a different production cost")
    recipes = [crafts[tool] for tool in wanted]
    station_ids = [row["tile"] for row in stations]
    return tuple(np.asarray(values, dtype=np.int32) for values in (
        wanted, [row["action"] for row in recipes], [row["costs"] for row in recipes],
        [[tile in row["stations"] for tile in station_ids] for row in recipes],
        station_ids, [row["action"] for row in stations], [row["costs"] for row in stations],
        [row["tile"] for row in mining],
    ))


def mechanics_proposal(observation, mode):
    """Return one suggested primitive action, or all zeros, for each public observation."""
    if mode not in ("none", "correct", "shuffled"):
        raise ValueError(f"Unknown mechanics guidance mode {mode!r}")
    if observation.shape[-1] < 1345:
        raise ValueError("Mechanics guidance requires Classic's public symbolic observation")
    batch = observation.shape[:-1]
    if mode == "none":
        return jnp.zeros((*batch, 17), jnp.float32)

    (tool_slots, craft_actions, craft_costs, craft_stations, station_tiles,
     place_actions, place_costs, resource_tiles) = map(jnp.asarray, _rule_arrays(mode))
    view = observation[..., :1323].reshape((*batch, 7, 9, 21))
    terrain = jnp.argmax(view[..., :17], axis=-1)
    inventory = jnp.rint(10 * observation[..., 1323:1335]).astype(jnp.int32)
    # The four cardinal directions are in Classic's LEFT, RIGHT, UP, DOWN order.
    dy = jnp.array([0, 0, -1, 1])
    dx = jnp.array([-1, 1, 0, 0])
    adjacent = terrain[..., 3+dy, 4+dx]
    facing = jnp.argmax(observation[..., 1339:1343], axis=-1)
    open_tiles = (adjacent == 2) | (adjacent == 6) | (adjacent == 7) | (adjacent == 13)
    occupied = view[..., 3+dy, 4+dx, 17:20].any(axis=-1)
    traversable = open_tiles & ~occupied

    def select_column(array, column):
        return jnp.take_along_axis(array, column[..., None], axis=-1)[..., 0]

    missing_tools = inventory[..., tool_slots] == 0
    needs_tool = missing_tools.any(axis=-1)
    stage = jnp.argmax(missing_tools, axis=-1)
    required_stations = craft_stations[stage].astype(jnp.bool_)
    visible_station = (terrain[..., None] == station_tiles).any(axis=(-2, -3))
    near_station = (terrain[..., 2:5, 3:6, None] == station_tiles).any(axis=(-2, -3))
    # The player cannot stand on a workstation during ordinary play.
    to_build = required_stations & ~visible_station
    costs = craft_costs[stage] + (to_build[..., :, None] * place_costs).sum(axis=-2)
    need_material = inventory[..., :4] < costs
    collecting = needs_tool & need_material.any(axis=-1)
    missing_station = required_stations & ~near_station
    preparing = needs_tool & ~collecting & missing_station.any(axis=-1)
    station_index = jnp.argmax(missing_station, axis=-1)
    placing = preparing & select_column(to_build, station_index)
    crafting = needs_tool & ~collecting & ~preparing

    # Pick the closest currently visible needed resource. When a resource is
    # next to the agent, turn toward it before interacting. Distant goals use
    # a downhill cardinal step on visible clear ground; PPO handles detours.
    material_goals = jnp.zeros_like(terrain, dtype=jnp.bool_)
    for index in range(4):
        material_goals |= (terrain == resource_tiles[index]) & need_material[..., index, None, None]
    goals = jnp.where(collecting[..., None, None], material_goals, terrain == resource_tiles[4])
    goals = jnp.where(preparing[..., None, None], terrain == station_tiles[station_index][..., None, None], goals)
    yy = jnp.arange(7)[:, None] - 3
    xx = jnp.arange(9)[None, :] - 4
    distances = jnp.abs(yy) + jnp.abs(xx)
    best = jnp.argmin(jnp.where(goals, distances, 99).reshape((*batch, 63)), axis=-1)
    row, col = best // 9 - 3, best % 9 - 4
    distance = jnp.abs(row) + jnp.abs(col)
    next_distance = jnp.abs(row[..., None] - dy) + jnp.abs(col[..., None] - dx)
    downhill = (next_distance < distance[..., None]) & (traversable | (next_distance == 0))
    navigation = jnp.argmax(downhill, axis=-1) + 1
    navigate = goals.any(axis=(-2, -1)) & downhill.any(axis=-1)
    suggested = jnp.where(navigate, navigation, -1)
    facing_goal = select_column(goals[..., 3+dy, 4+dx], facing)
    suggested = jnp.where(facing_goal & ~preparing, 5, suggested)

    place_here = select_column(traversable, facing)
    orient = jnp.where(traversable.any(axis=-1), jnp.argmax(traversable, axis=-1) + 1, -1)
    placement = jnp.where(place_here, place_actions[station_index], orient)
    suggested = jnp.where(placing, placement, suggested)
    suggested = jnp.where(crafting, craft_actions[stage], suggested)

    # A fixed progression hint takes no position on survival emergencies.
    # All of these values belong to the standard observation, including mobs.
    danger = (view[..., 3+dy, 4+dx, 17].any(axis=-1)
              | view[..., 3+dy, 4+dx, 19].any(axis=-1))
    low_vital = (observation[..., 1335:1339] < 0.25).any(axis=-1)
    finished_or_unsafe = (inventory[..., 4] > 0) | (observation[..., 1344] > 0) | low_vital | danger
    suggested = jnp.where(finished_or_unsafe, -1, suggested)
    return jax.nn.one_hot(suggested, 17, dtype=jnp.float32)
