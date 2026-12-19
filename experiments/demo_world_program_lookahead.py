"""Exhaustive two-action lookahead with the saved Craftax world program, on CPU."""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from craftax.craftax_classic.constants import Action, BlockType
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset
from models.stablehlo_world_program import SavedWorldProgram

PROGRAM = ROOT / "concept_mapping/runs/full_world_transition_program_v1/programs"
OUT = ROOT / "concept_mapping/runs/world_program_lookahead_demo/results.json"
ACTIONS = tuple(action.value for action in Action)
DISCOUNT = 0.99
PLANNING_SEEDS = (784200, 784201, 784202, 784203)
EXECUTION_SEEDS = range(784300, 784316)


def full_state(result):
    return {name: value for name, value in result.items() if name.startswith("state.")}


def select_start(reset):
    """Select by visible geometry alone: one tree off to the side, grass elsewhere."""
    for world_seed in range(256):
        result = reset({"key": jax.random.PRNGKey(world_seed)})
        y, x = map(int, result["state.player_position"])
        terrain = np.asarray(result["state.map"])
        tiles = terrain[[y, y, y-1, y+1], [x-1, x+1, x, x]]
        facing = int(result["state.player_direction"])
        if (np.count_nonzero(tiles == BlockType.TREE.value) == 1
                and np.count_nonzero(tiles == BlockType.GRASS.value) == 3
                and tiles[facing-1] == BlockType.GRASS.value):
            return world_seed, full_state(result), [BlockType(int(t)).name for t in tiles]
    raise ValueError("No example with the declared starting geometry")


def choose_plans(step, start):
    first_scores = np.zeros(len(ACTIONS))
    pair_scores = np.zeros((len(ACTIONS), len(ACTIONS)))
    for seed in PLANNING_SEEDS:
        first_key, second_key = jax.random.split(jax.random.PRNGKey(seed))
        for first in ACTIONS:
            result = step({**start, "action": first, "key": first_key})
            reward = float(result["reward"])
            first_scores[first] += reward
            if bool(result["done"]):
                pair_scores[first] += reward
                continue
            child = full_state(result)
            for second in ACTIONS:
                predicted = step({**child, "action": second, "key": second_key})
                pair_scores[first, second] += reward + DISCOUNT * float(predicted["reward"])
    return first_scores / len(PLANNING_SEEDS), pair_scores / len(PLANNING_SEEDS)


def evaluate(env, start, plan):
    """Execute a fixed chosen sequence with separate random streams in the actual engine."""
    _, reset_state = env.reset(jax.random.PRNGKey(start), env.default_params)
    trials = []
    for seed in EXECUTION_SEEDS:
        state = reset_state
        rewards = []
        for action, key in zip(plan, jax.random.split(jax.random.PRNGKey(seed)), strict=True):
            _, state, reward, done, _ = env.step(key, state, jnp.int32(action), env.default_params)
            rewards.append(float(reward))
            if bool(done):
                break
        trials.append(dict(seed=seed, rewards=rewards, wood=int(state.inventory.wood)))
    return dict(actions=[Action(a).name for a in plan],
                mean_discounted_reward=float(np.mean([sum(DISCOUNT**t * r for t, r in enumerate(trial["rewards"]))
                                                      for trial in trials])),
                trials_with_wood=sum(t["wood"] > 0 for t in trials), trials=trials)


def main():
    reset = SavedWorldProgram(PROGRAM, "reset")
    step = SavedWorldProgram(PROGRAM, "step")
    seed, state, adjacent = select_start(reset)
    first, pairs = choose_plans(step, state)
    # Give the greedy first move its best forecast second move as a strong comparison.
    greedy = int(first.argmax())
    best = tuple(map(int, np.unravel_index(pairs.argmax(), pairs.shape)))
    greedy_plan = (greedy, int(pairs[greedy].argmax()))
    env = CraftaxClassicSymbolicEnvNoAutoReset()
    result = dict(world_seed=seed, geometry_selection=select_start.__doc__,
                  facing=Action(int(state["state.player_direction"])).name,
                  adjacent_left_right_up_down=adjacent, discount=DISCOUNT, planning_seeds=PLANNING_SEEDS,
                  number_of_action_sequences=int(pairs.size), reward="ordinary unmodified game reward",
                  tie_break="lowest action ID, then lowest second action ID",
                  first_action_mean_rewards=first.tolist(), best_pair_reward=float(pairs.max()),
                  best_pair_ties=int(np.count_nonzero(pairs == pairs.max())),
                  best_two_step_score_by_first_action=pairs.max(axis=1).tolist(),
                  planner_privileged_full_state=True, world_program_sha256=step.signature["sha256"],
                  one_step_then_best_continuation=evaluate(env, seed, greedy_plan),
                  two_step=evaluate(env, seed, best))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2) + "\n")
    for condition in ("one_step_then_best_continuation", "two_step"):
        s = result[condition]
        print(condition, s["actions"], s["mean_discounted_reward"], s["trials_with_wood"])
    print("world", seed, "geometry", adjacent, "best-plan ties", result["best_pair_ties"])


if __name__ == "__main__":
    main()
