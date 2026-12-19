"""Count observed material interactions after fitting the offline model."""

import argparse
from collections import Counter
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.offline_transition_data import load_transitions

RUNS = ROOT / "concept_mapping/runs"
ORIGINAL = RUNS / "sru_v3_xyt_14b_world_replays_seed271126/diamond_analysis/episode_trace.npz"
OUTPUT = RUNS / "offline_transition_rules_v1"


def load_observed(path):
    data = load_transitions(path)
    with np.load(path, allow_pickle=False) as trace:
        # Classic's symbolic renderer appends light then is_sleeping at 1343:1345.
        asleep = trace["obs"][data.steps, 1344]
    if not np.isin(asleep, [0, 1]).all():
        raise ValueError("Malformed observation is_sleeping flag")
    return data, asleep.astype(bool)


def count_outcomes(data, rows, inventory_slot):
    current_tile = data.neighbors[rows, 0]
    next_tile = data.next_neighbors[rows, 0]
    delta = data.next_inventory[rows, inventory_slot] - data.inventory[rows, inventory_slot]
    outcomes = Counter(zip(next_tile.tolist(), delta.tolist()))
    return {
        "attempts": len(delta),
        "converted": int((next_tile != current_tile).sum()),
        "gained": int((delta > 0).sum()),
        "outcomes": [{"next_front_tile_id": tile, "inventory_delta": delta, "count": count}
                     for (tile, delta), count in sorted(outcomes.items())],
    }


def material_counts(data, rows, terrain_id, inventory_slot, flags):
    attempts = rows & (data.actions == 5) & (data.neighbors[:, 0] == terrain_id)
    counts = count_outcomes(data, attempts, inventory_slot)
    if flags:
        strata = []
        for values in product([False, True], repeat=len(flags)):
            selected = attempts.copy()
            for flag, value in zip(flags.values(), values):
                selected &= flag == value
            strata.append({**dict(zip(flags, values)), **count_outcomes(data, selected, inventory_slot)})
        counts["strata"] = strata
    return counts


def audit(data, asleep, rows):
    return {
        "transitions": int(rows.sum()),
        "tree": material_counts(data, rows, 5, 0, {}),
        "stone": material_counts(data, rows, 4, 1, {
            "has_wood_pickaxe": data.inventory[:, 6] > 0,
            "asleep_before_action": asleep,
            "stone_count_equals_9": data.inventory[:, 1] == 9,
        }),
        "iron": material_counts(data, rows, 9, 3, {"has_stone_pickaxe": data.inventory[:, 7] > 0}),
        "diamond": material_counts(data, rows, 10, 4, {"has_iron_pickaxe": data.inventory[:, 8] > 0}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=ORIGINAL)
    parser.add_argument("--independent", type=Path, default=OUTPUT / "independent_episode_00.npz")
    parser.add_argument("--additional-test", type=Path, action="append", default=[])
    parser.add_argument("--training-end", type=int, default=1155)
    parser.add_argument("--output", type=Path, default=OUTPUT / "examples.json")
    args = parser.parse_args()
    original, sleep = load_observed(args.trace)
    independent, independent_sleep = load_observed(args.independent)
    training = original.steps < args.training_end
    report = {
        "source_trace": str(args.trace.resolve()),
        "independent_trace": str(args.independent.resolve()),
        "training_step_end_exclusive": args.training_end,
        "definitions": {
            "attempt": "Recorded DO (action 5) with this material in the pre-action front tile.",
            "converted": "That physical tile changed type in the next observation.",
            "gained": "The matching inventory slot increased in the next observation.",
            "terrain_ids": {"grass": 2, "stone": 4, "tree": 5, "path": 7, "iron": 9, "diamond": 10},
            "inventory_slots": {"wood": 0, "stone": 1, "iron": 3, "diamond": 4,
                                "wood_pickaxe": 6, "stone_pickaxe": 7, "iron_pickaxe": 8},
            "sleep_observation_index": 1344,
        },
        "training_prefix": audit(original, sleep, training),
        "same_world_suffix": audit(original, sleep, ~training),
        "independent_world": audit(independent, independent_sleep, np.ones(len(independent.steps), dtype=bool)),
    }
    report["additional_traces"] = {}
    for path in args.additional_test:
        if path.stem in report:
            parser.error(f"Duplicate panel name {path.stem}")
        data, asleep = load_observed(path)
        report["additional_traces"][path.stem] = str(path.resolve())
        report[path.stem] = audit(data, asleep, np.ones(len(data.steps), dtype=bool))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
