"""Compile local mining and crafting rules by intervening on the saved world program."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.stablehlo_world_program import SavedWorldProgram


def extract(directory):
    step = SavedWorldProgram(directory, "step")
    with np.load(directory / "examples/regular_step.npz") as fixture:
        base = {name[3:]: fixture[name] for name in fixture if name.startswith("in/")}
    inventory = [name for name in base if name.startswith("state.inventory.")]
    if len(inventory) != 12:
        raise ValueError("Unexpected public inventory layout")
    counts = np.zeros(len(inventory), dtype=np.int32)
    position = base["state.player_position"]
    y, x = position
    for name in base:
        if name.endswith(".mask") or name == "state.mob_map":
            base[name] = np.zeros_like(base[name])
    base["state.player_direction"] = np.int32(2)  # right
    base["state.is_sleeping"] = np.bool_(False)
    for name in base:
        if name.startswith("params.spawn_"):
            base[name] = np.zeros_like(base[name])
    trial_count = 0

    def trial(action, front, inv, stations=()):
        nonlocal trial_count
        trial_count += 1
        terrain = base["state.map"].copy()
        terrain[y-1:y+2, x-1:x+2] = 2  # grass
        terrain[y, x+1] = front
        for index, station in enumerate(stations):
            terrain[y-1, x-1 + index] = station
        inputs = dict(base, action=action)
        inputs["state.map"] = terrain
        inputs.update(zip(inventory, inv))
        result = step(inputs)
        delta = np.array([int(result[name]) for name in inventory], dtype=np.int32) - inv
        return delta, int(result["state.map"][y, x+1]), np.array(result["state.player_position"])

    mining = []
    for tile in (5, 4, 8, 9, 10):  # visible tree, stone, coal, iron, diamond
        gains = []
        for subset in range(8):
            inv = counts.copy()
            inv[6:9] = [(subset >> bit) & 1 for bit in range(3)]
            delta, successor_tile, _ = trial(5, tile, inv)
            positive = np.flatnonzero(delta > 0)
            if len(positive):
                if len(positive) != 1 or successor_tile == tile:
                    raise ValueError("Ambiguous mining effect")
                gains.append((subset, int(positive[0])))
        gate = min(mask for mask, _ in gains)
        if ({mask for mask, _ in gains} != {mask for mask in range(8) if mask & gate == gate}
                or len({slot for _, slot in gains}) != 1 or gate.bit_count() > 1):
            raise ValueError("Inventory interventions did not identify a single prerequisite")
        mining.append(dict(tile=tile, product=gains[0][1], tool=gate.bit_length()+5 if gate else None))

    crafts = []
    for action in (11, 12, 13, 14, 15, 16):
        inv = counts.copy()
        inv[:4] = 3
        delta, _, _ = trial(action, 2, inv, (11, 12))
        positive = np.flatnonzero(delta > 0)
        if len(positive) != 1:
            raise ValueError("Craft has no unique product")
        product = int(positive[0])
        costs = np.maximum(-delta, 0)
        successes = []
        for mask in range(4):
            landmarks = tuple(station for bit, station in enumerate((11, 12)) if mask & (1 << bit))
            observed, _, _ = trial(action, 2, costs, landmarks)
            if np.array_equal(observed, delta):
                successes.append(mask)
        required = min(successes)
        if set(successes) != {mask for mask in range(4) if mask & required == required}:
            raise ValueError("Non-conjunctive station effect")
        stations = [station for bit, station in enumerate((11,12)) if required & (1 << bit)]
        for index in np.flatnonzero(costs):
            missing = costs.copy()
            missing[index] -= 1
            if trial(action, 2, missing, stations)[0][product]:
                raise ValueError("Predicted ingredient threshold failed")
        crafts.append(dict(action=action, product=product, costs=costs[:4].tolist(), stations=stations))

    workstations = []
    for action in (8, 9):
        inv = counts.copy()
        inv[:4] = 4
        delta, tile, _ = trial(action, 2, inv)
        costs = np.maximum(-delta, 0)
        if tile == 2 or not costs.any() or trial(action, 2, costs)[1] != tile:
            raise ValueError("Unexpected station placement effect")
        for index in np.flatnonzero(costs):
            missing = costs.copy()
            missing[index] -= 1
            if trial(action, 2, missing)[1] == tile:
                raise ValueError("Unexpected placement threshold")
        workstations.append(dict(action=action, tile=tile, costs=costs[:4].tolist()))
    manifest = json.loads((directory / "manifest.json").read_text())
    return dict(step_sha256=manifest["programs"]["step"]["sha256"], oracle_queries=trial_count,
                mining=mining, crafts=crafts, workstations=workstations)


if __name__ == "__main__":
    program = ROOT / "concept_mapping/runs/full_world_transition_program_v1/programs"
    table = extract(program)
    output = ROOT / "models/ppo_mechanics_rules.json"
    output.write_text(json.dumps(table, indent=2) + "\n")
    print(f"Wrote {output} from {table['oracle_queries']} standalone program interventions.")
