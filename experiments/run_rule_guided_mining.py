"""Test whether learned mining prerequisites change a controller's behavior."""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.mining_behavior_fixture import MiningEpisode, MOVE_ACTIONS, read_observation
from experiments.mining_behavior_recipes import learn_recipes
from models.rule_goal_controller import ActionRule, RuleGoalController

RUNS = ROOT / "concept_mapping/runs"
RESULTS = RUNS / "active_mining_prerequisites_v1/results.json"
OUTPUT = RUNS / "rule_guided_mining_v1"
METHODS = ("rules", "guard_hidden", "feedback")
CONDITIONS = (("stone", "primary"), ("diamond", "primary"),
              ("diamond", "one_wood"), ("stone", "equipped"), ("diamond", "equipped"))


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def frozen_operators():
    trials = json.loads(RESULTS.read_text())["tasks"]
    mining = {}
    for kind, task in trials.items():
        goal = int(np.flatnonzero(np.array(task["effect_inventory_delta"]) > 0).item())
        guard = task["confirmed_guard"]
        if not guard:
            raise ValueError("Expected an identified inventory prerequisite")
        mining[kind] = ActionRule(action=task["action"], gain_slot=goal, front_tile=task["front"],
                                  required_items=tuple((slot, 1) for slot in guard))
    slots = sorted({slot for rule in mining.values() for slot, _ in rule.required_items})
    fitted = learn_recipes(slots)
    producers = [ActionRule(action=r.action, gain_slot=slot, near_tiles=r.landmarks,
                            required_items=tuple((i, val) for i, val in enumerate(r.costs) if val))
                 for slot, r in fitted.items()]
    return trials, mining, producers, fitted


def terrain_at(view, pose, target):
    center = np.array(view.terrain.shape) // 2
    idx = center + target - pose
    if ((idx < 0) | (idx >= view.terrain.shape)).any():
        return None
    return int(view.terrain[tuple(idx)])


def play(seed, kind, condition, method, tasks, mining, producers, horizon):
    main = mining[kind]
    goal = main.gain_slot
    equipped = condition == "equipped"
    ep = MiningEpisode(seed, kind, equipped=equipped,
                       extra_wood=int(kind == "diamond" and condition == "primary"))
    supplied_rules = list(mining.values())
    if method != "rules":
        supplied_rules = [replace(rule, required_items=()) for rule in supplied_rules]
    order = np.random.default_rng(seed + 12000).permutation(len(producers))
    policy = RuleGoalController(goal, supplied_rules, [producers[i] for i in order], MOVE_ACTIONS,
                                try_recipes_on_failure=method == "feedback")
    initial = read_observation(ep.obs)
    target = np.array(initial.facing)
    pose = np.zeros(2, dtype=int)
    if terrain_at(initial, pose, target) != main.front_tile:
        raise ValueError("Starting observation does not show the intended ore")
    view = initial
    log = []
    success = False
    stop = "action_limit"
    until_tool = None
    ore_hidden_at_tool = False
    first_craft = None
    requested_tool = main.required_items[0][0]
    for step in range(1, horizon + 1):
        action = policy.next_action(view.terrain, view.inventory, view.facing, view.displacement)
        if action is None:
            stop = str(policy.intent)
            break
        action = int(action)
        original_in_view = terrain_at(view, pose, target) is not None
        facing_original = np.array_equal(pose + view.facing, target)
        new_obs, done = ep.step(action)
        nxt = read_observation(new_obs)
        new_pose = pose + nxt.displacement
        delta = nxt.inventory - view.inventory
        new_tools = [r.gain_slot for r in producers if delta[r.gain_slot] > 0]
        if new_tools and first_craft is None:
            first_craft = new_tools[0]
        if delta[requested_tool] > 0 and until_tool is None:
            until_tool = step
            ore_hidden_at_tool = not original_in_view
        event = dict(step=step, action=action, intent=str(policy.intent),
                     from_position=pose.tolist(), to_position=new_pose.tolist(),
                     facing_original_ore=bool(facing_original), ore_visible=original_in_view,
                     new_items={str(int(i)):int(delta[i]) for i in np.flatnonzero(delta)})
        log.append(event)
        if nxt.inventory[goal] > initial.inventory[goal]:
            success = bool(facing_original and action == main.action and
                           terrain_at(nxt, new_pose, target) == tasks[kind]["effect_front_after"])
            if not success:
                raise AssertionError("Resource gained away from the original target")
            stop = "original_ore_mined"
            break
        if done:
            stop = "episode_terminated"
            break
        view, pose = nxt, new_pose
    movements = sum(t["to_position"] != t["from_position"] for t in log)
    row = dict(seed=seed, material=kind, condition=condition, method=method, success=success,
               actions=len(log), movement_steps=movements, first_tool_crafted=first_craft,
               required_tool_step=until_tool, ore_hidden_at_required_craft=ore_hidden_at_tool,
               failed_interactions=sum(t["action"] == main.action and not t["new_items"] for t in log),
               stop_reason=stop)
    return row, log


def summarize(rows):
    won = [r for r in rows if r["success"]]
    steps = [r["actions"] for r in won]
    return dict(episodes=len(rows), successes=len(won),
                median_actions_on_success=median(steps) if steps else None,
                success_action_range=[min(steps), max(steps)] if steps else None,
                crafted_required_tool=sum(r["required_tool_step"] is not None for r in rows),
                hidden_at_required_craft=sum(r["ore_hidden_at_required_craft"] for r in rows),
                failed_interactions=sum(r["failed_interactions"] for r in rows),
                first_tool_counts=dict(Counter(str(r["first_tool_crafted"]) for r in rows)),
                stop_reasons=dict(Counter(r["stop_reason"] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worlds", type=int, default=32)
    parser.add_argument("--first-seed", type=int, default=56100)
    parser.add_argument("--horizon", type=int, default=48)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.worlds <= 0 or args.horizon <= 0:
        parser.error("World count and action budget must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    tasks, mining, producers, fitted = frozen_operators()
    save_json(args.output / "operators.json", dict(
        mining_source=str(RESULTS.relative_to(ROOT)),
        mining={k:asdict(v) for k,v in mining.items()},
        crafting={str(slot):asdict(r) for slot,r in fitted.items()}))
    rows = []
    with (args.output / "action_traces.jsonl").open("w") as traces:
        for seed in range(args.first_seed, args.first_seed+args.worlds):
            for kind, condition in CONDITIONS:
                for method in METHODS:
                    row, log = play(seed, kind, condition, method, tasks, mining, producers, args.horizon)
                    rows.append(row)
                    traces.write(json.dumps(dict(seed=seed, material=kind, condition=condition,
                                                 method=method, actions=log))+"\n")
    summary = {}
    for kind, condition in CONDITIONS:
        key = f"{kind}_{condition}"
        summary[key] = {}
        for method in METHODS:
            subset = [r for r in rows if (r["material"],r["condition"],r["method"]) ==
                      (kind,condition,method)]
            summary[key][method] = summarize(subset)
        print(key, [(k,v["successes"],v["median_actions_on_success"])
                    for k,v in summary[key].items()], flush=True)
    with (args.output / "episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    save_json(args.output / "results.json", dict(first_seed=args.first_seed, worlds=args.worlds,
              episodes=len(rows), action_budget=args.horizon, conditions=summary))


if __name__ == "__main__":
    main()
