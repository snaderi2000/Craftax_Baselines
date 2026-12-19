"""Score the frozen mining guards on ordinary play across four recorded worlds."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.audit_offline_transition_examples import ORIGINAL, OUTPUT as REPLAYS, RUNS, load_observed
from models.active_prerequisites import EditSignature

RUN = RUNS / "active_mining_prerequisites_v1"
TRACES = {
    "14b_demo_world": ORIGINAL,
    "14b_other_world": REPLAYS / "independent_episode_00.npz",
    "5b_world_0": REPLAYS / "cross_policy_5b_ep00.npz",
    "5b_world_1": REPLAYS / "cross_policy_5b_ep01.npz",
}
DEMO_STEPS = {"stone": 31, "diamond": 1555}


def assess(data, asleep, action, terrain, signature, guard, output_slot, demo_step):
    rows = (data.actions == action) & (data.neighbors[:, 0] == terrain)
    inv, front = data.inventory[rows], data.neighbors[rows, :1]
    next_inv, next_front = data.next_inventory[rows], data.next_neighbors[rows, :1]
    fires = (inv[:, guard] > 0).all(axis=1)
    exact = signature.matches(inv, front, next_inv, next_front)
    inventory_copied = (inv == next_inv).all(axis=1)
    front_copied = (front == next_front).all(axis=1)
    front_expected = (signature.apply(inv, front)[1] == next_front).all(axis=1)
    copied = inventory_copied & front_copied
    terrain_only = inventory_copied & ~front_copied & front_expected
    return {
        "demonstration": data.steps[rows] == demo_step,
        "awake": ~asleep[rows],
        "free_capacity": inv[:, output_slot] < 9,
        "guard_fires": fires,
        "exact_edit": exact,
        "exact_copy": copied,
        "terrain_only": terrain_only,
        "other_outcome": ~(exact | copied | terrain_only),
        "correct": (fires & exact) | (~fires & copied),
    }


def count(events, mask):
    keys = ("guard_fires", "exact_edit", "exact_copy", "terrain_only", "other_outcome", "correct")
    return {"attempts": int(mask.sum()), **{k: int((mask & events[k]).sum()) for k in keys},
            "guard_absent_attempts": int((mask & ~events["guard_fires"]).sum())}


def summary(events):
    all_rows = np.ones(len(events["awake"]), dtype=bool)
    return {
        "all": count(events, all_rows),
        "excluding_demonstration": count(events, ~events["demonstration"]),
        "strata": [
            {"awake": awake, "free_capacity": free,
             **count(events, (events["awake"] == awake) & (events["free_capacity"] == free))}
            for awake in (True, False) for free in (True, False)
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RUN / "results.json")
    parser.add_argument("--output", type=Path, default=RUN / "natural_transfer.json")
    args = parser.parse_args()
    learned = json.loads(args.results.read_text())["tasks"]
    trajectories = {name: load_observed(path) for name, path in TRACES.items()}
    demo = trajectories["14b_demo_world"][0]
    tasks = {}
    for task, step in DEMO_STEPS.items():
        guard = learned[task]["confirmed_guard"]
        if guard is None:
            raise ValueError(f"No confirmed guard for {task}")
        row = np.flatnonzero(demo.steps == step).item()
        sig = EditSignature.from_example(demo.inventory[row], demo.neighbors[row, :1],
                                         demo.next_inventory[row], demo.next_neighbors[row, :1])
        output_slot = np.flatnonzero(np.asarray(sig.inventory_delta) > 0).item()
        tile = int(demo.neighbors[row, 0])
        action = int(demo.actions[row])
        panels = {name: assess(data, asleep, action, tile, sig, guard, output_slot,
                               step if name == "14b_demo_world" else -1)
                  for name, (data, asleep) in trajectories.items()}
        pooled = {k: np.concatenate([panel[k] for panel in panels.values()]) for k in panels["14b_demo_world"]}
        tasks[task] = {
            "action": action, "front": tile, "confirmed_guard": guard,
            "resource_slot": output_slot, "demo_step": step,
            "all_worlds": summary(pooled), "worlds": {name: summary(v) for name, v in panels.items()},
        }
    results = {
        "source_results": args.results.name,
        "traces": {name: str(path.relative_to(ROOT)) for name, path in TRACES.items()},
        "transitions_per_world": {name: len(data.steps) for name, (data, _) in trajectories.items()},
        "target": "Joint next state of all twelve inventory counts and the same physical front tile.",
        "strata_definition": "Use pre-action sleeping state and whether the target inventory is below nine.",
        "interpretation": "Observational transfer from controlled awake, uncapped conditions; the source "
                          "demonstration is counted explicitly and also removed in a separate summary.",
        "tasks": tasks,
    }
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
