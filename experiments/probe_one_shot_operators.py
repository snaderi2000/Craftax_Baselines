"""Exercise a non-gradient operator memory on controlled Craftax Classic encounters.

Run with python experiments/probe_one_shot_operators.py. The fixture supplies
demonstration actions and test goals. The memory receives numeric observation
features and actions. During testing a greedy policy executes the first step
of each retrieved plan and replans from the actual successor observation.
"""

import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Action, BlockType
from craftax.craftax_env import make_craftax_env_from_name

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models.one_shot_operators import OperatorMemory, Scene


# Renderer order: left, right, up, down. Row/column coordinates in the 7x9 view.
OFFSETS = ((0, -1), (0, 1), (-1, 0), (1, 0))
STONE_SLOT, DIAMOND_SLOT = 1, 4


def expect(actual, expected):
    if actual != expected:
        raise AssertionError(f"Expected {expected!r}, got {actual!r}")


def read_scene(observation):
    obs = np.asarray(observation)
    terrain = obs[:1323].reshape(7, 9, 21)[..., :17].argmax(axis=-1)
    direction = int(obs[1339:1343].argmax())
    neighbors = tuple(int(terrain[3 + dy, 4 + dx]) for dy, dx in OFFSETS)
    items = tuple(np.rint(10 * obs[1323:1335]).astype(int).tolist())
    return Scene(front=neighbors[direction], other_neighbors=neighbors[:direction] + neighbors[direction + 1:],
                 inventory=items)


def encounter(env, seed, tile, *, table=False, **items):
    """Stage only the encounter; everything outside the small clearing is generated."""
    _, state = env.reset(jax.random.PRNGKey(seed), env.default_params)
    pose_rng = np.random.default_rng(seed)
    row, col = map(int, pose_rng.integers(10, 54, size=2))
    direction = seed % len(OFFSETS)
    dy, dx = OFFSETS[direction]
    terrain = state.map.at[row-1:row+2, col-1:col+2].set(BlockType.GRASS.value)
    terrain = terrain.at[row + dy, col + dx].set(tile.value)
    if table:
        ty, tx = next(offset for offset in OFFSETS if offset != (dy, dx))
        terrain = terrain.at[row + ty, col + tx].set(BlockType.CRAFTING_TABLE.value)
    state = state.replace(map=terrain, player_position=jnp.array([row, col]), player_direction=direction + 1,
                          inventory=state.inventory.replace(**items))
    return read_scene(env.get_obs(state)), state


def step(env, state, action, seed):
    obs, state, _, done, _ = env.step(jax.random.PRNGKey(seed), state, int(action), env.default_params)
    if bool(done):
        raise AssertionError("Unexpected terminal transition in the controlled encounter")
    return read_scene(obs), state


def demonstrate(env, memory, scene_and_state, action, seed):
    before, state = scene_and_state
    after, _ = step(env, state, action.value, seed)
    memory.observe(before, action.value, after)
    return before, after


def execute_goal(env, memory, scene_and_state, goal, length, seed):
    scene, state = scene_and_state
    start_count = scene.inventory[goal]
    actions = []
    for t in range(length):
        plan = memory.plan(scene, goal)
        if not plan:
            raise AssertionError(f"No plan for inventory slot {goal} on step {t}")
        actions.append(plan[0])
        scene, state = step(env, state, actions[-1], seed + t)
    if scene.inventory[goal] <= start_count:
        raise AssertionError(f"Plan did not increase inventory slot {goal}: {actions}")
    return actions


def probe(env, seed, trials):
    result = {}
    for tile, tool, goal in ((BlockType.STONE, "wood_pickaxe", STONE_SLOT),
                             (BlockType.DIAMOND, "iron_pickaxe", DIAMOND_SLOT)):
        memory = OperatorMemory()
        training = encounter(env, seed, tile, **{tool: 1})
        expect(memory.plan(training[0], goal), ())
        demonstrate(env, memory, training, Action.DO, seed + 1)
        for i in range(trials):
            held_out = encounter(env, seed + 100 + i, tile, coal=1, iron_sword=1, **{tool: 1})
            expect(memory.assess(held_out[0], Action.DO.value, goal), "supported")
            expect(execute_goal(env, memory, held_out, goal, 1, seed + 200 + i), [Action.DO.value])
        wrong_tile, _ = encounter(env, seed + 300, BlockType.GRASS, **{tool: 1})
        expect(memory.plan(wrong_tile, goal), ())
        result[tile.name.lower()] = {"successful_demonstrations": 1, "held_out_successes": trials}

    # The first successful scene contains both a pickaxe and a decoy.
    memory = OperatorMemory()
    def diamond(**items):
        return encounter(env, seed + 400, BlockType.DIAMOND, **items)

    demonstrate(env, memory, diamond(iron_pickaxe=1, iron_sword=1), Action.DO, seed + 401)
    demonstrate(env, memory, diamond(), Action.DO, seed + 401)
    sword_only = diamond(iron_sword=1)
    pick_only = diamond(iron_pickaxe=1)
    def status(pair):
        return memory.assess(pair[0], Action.DO.value, DIAMOND_SLOT)

    expect(status(sword_only), "uncertain")
    expect(status(pick_only), "uncertain")
    demonstrate(env, memory, sword_only, Action.DO, seed + 401)
    expect(status(sword_only), "unsupported")
    expect(status(pick_only), "uncertain")
    demonstrate(env, memory, pick_only, Action.DO, seed + 401)
    expect(status(pick_only), "supported")
    expect(memory.plan(sword_only[0], DIAMOND_SLOT), ())
    result["decoy_test"] = {"sword_before_disambiguation": "uncertain", "sword_after_failure": "unsupported",
                            "pickaxe_after_pickaxe_only_success": "supported"}

    memory = OperatorMemory()
    def workshop(n, **items):
        return encounter(env, n, BlockType.STONE, table=True, **items)

    demonstrate(env, memory, workshop(seed + 500, wood=1), Action.MAKE_WOOD_PICKAXE, seed + 501)
    demonstrate(env, memory, workshop(seed + 502, wood_pickaxe=1), Action.DO, seed + 503)
    demonstrate(env, memory, workshop(seed + 504), Action.DO, seed + 505)
    expected = [Action.MAKE_WOOD_PICKAXE.value, Action.DO.value]
    for i in range(trials):
        held_out = workshop(seed + 600 + i, wood=1, sapling=1)
        expect(memory.plan(held_out[0], STONE_SLOT), tuple(expected))
        expect(execute_goal(env, memory, held_out, STONE_SLOT, 2, seed + 700 + 2*i), expected)
    no_materials, _ = workshop(seed + 800)
    expect(memory.plan(no_materials, STONE_SLOT), ())
    result["composition"] = {"successful_demonstrations": 2, "failed_demonstrations": 1,
                             "demonstrated_complete_sequences": 0, "held_out_successes": trials,
                             "actions": [Action(a).name for a in expected]}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=4719)
    parser.add_argument("--trials", type=int, default=8)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    with jax.default_device(jax.devices("cpu")[0]):
        env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
        result = probe(env, args.seed, args.trials)
    print(json.dumps({"seed": args.seed, "trials_per_task": args.trials, **result}, indent=2))


if __name__ == "__main__":
    main()
