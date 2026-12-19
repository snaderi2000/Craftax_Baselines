"""Discover a prerequisite from one recorded effect plus actively chosen Craftax trials."""

import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.offline_transition_data import load_transitions
from experiments.prerequisite_encounters import INVENTORY_FIELDS, generate_encounters
from models.active_prerequisites import EditSignature, GuardSpace

RUNS = ROOT / "concept_mapping/runs"
TRACE = RUNS / "sru_v3_xyt_14b_world_replays_seed271126/diamond_analysis/episode_trace.npz"
OUTPUT = RUNS / "active_mining_prerequisites_v1"
QUERY_WORLDS = tuple(range(48100, 48108))
TEST_WORLDS = tuple(range(49100, 49116))
MAX_QUERIES = 12
PRIMARY_BUDGET = 4


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def classify(observed, effect, action):
    if not (observed.actions == action).all():
        raise ValueError("Fixture action differs from the demonstration")
    matched = effect.matches(observed.inventory, observed.front[:, None],
                             observed.next_inventory, observed.next_front[:, None])
    copied = ((observed.inventory == observed.next_inventory).all(axis=1)
              & (observed.front == observed.next_front))
    if not (matched ^ copied).all():
        raise ValueError("Encounter has an outcome outside the edit-or-copy hypothesis class")
    return matched


def initial_space(before):
    space = GuardSpace(len(before), max_literals=2)
    space.observe(before, True)
    return space


def menus(before):
    slots = np.flatnonzero(before)
    ids = np.arange(2 ** len(slots))
    counts = np.zeros((len(ids), len(before)), np.int32)
    counts[:, slots] = (ids[:, None] >> np.arange(len(slots))) & 1
    return counts


def search(before, menu, selector, rng, observe):
    """Only observe() returns a label, after selection. Mask IDs index the menu."""
    space = initial_space(before)
    eligible = np.arange(len(menu) - 1)  # Last row repeats the positive presence pattern.
    trajectory = [space.remaining]
    observations = []
    for _ in range(min(MAX_QUERIES, len(eligible))):
        if space.identified is not None:
            break
        if selector == "random":
            index = int(rng.integers(len(eligible)))
        else:
            index = space.choose(menu[eligible], rng)
            if index is None:
                break
        mask = int(eligible[index])
        happened = bool(observe(mask))
        space.observe(menu[mask], happened)
        if not space.remaining:
            raise ValueError("No hypothesis fits the accumulated trial outcomes")
        observations.append((mask, happened))
        trajectory.append(space.remaining)
        eligible = np.delete(eligible, index)
    return trajectory, observations


def heldout_table(material, before, action, effect, menu, output):
    """Query the simulator for all held-out loadouts, including irrelevant inventory."""
    rows = []
    positive = np.zeros(len(menu), dtype=int)
    # A change in this slot would affect capacity, so leave it at the demo count.
    fixed = np.asarray(effect.inventory_delta) != 0
    decoys = (before == 0) & ~fixed
    examples = []
    for seed in TEST_WORLDS:
        inputs = menu.copy()
        rng = np.random.default_rng(seed)
        inputs[:, decoys] = rng.integers(0, 2, size=int(decoys.sum()))
        obs = generate_encounters(seed, material, inputs)
        label = classify(obs, effect, action)
        positive += label
        rows.append(dict(world=seed, masks=len(menu), joint_edits=int(label.sum()),
                         unchanged=int((~label).sum())))
        examples.append((obs.inventory, obs.next_inventory, obs.front, obs.next_front))
    np.savez_compressed(output, world=np.asarray(TEST_WORLDS),
                        **{k: np.stack(v) for k, v in zip(
                            ("inventory", "next_inventory", "front", "next_front"), zip(*examples))})
    return rows, positive


def score(guards, menu, positives):
    # Surviving guards use only slots present in the demo. Each mask therefore
    # gives the same votes on every held-out world even with unrelated decoys.
    votes = np.zeros(len(menu), dtype=int)
    for guard in guards:
        votes += (menu[:, list(guard)] > 0).all(axis=1)
    yes, no = votes == len(guards), votes == 0
    negatives = len(TEST_WORLDS) - positives
    return dict(
        correct_edit=int(positives[yes].sum()), correct_copy=int(negatives[no].sum()),
        wrong=int(negatives[yes].sum() + positives[no].sum()),
        abstain_on_edit=int(positives[~(yes | no)].sum()),
        abstain_on_copy=int(negatives[~(yes | no)].sum()),
    )


def summarize(fits, menu, positives):
    cache = {}
    curves = []
    for budget in range(MAX_QUERIES + 1):
        merged = Counter()
        identified = 0
        for stages in fits:
            guards = stages[min(budget, len(stages) - 1)]
            if guards not in cache:
                cache[guards] = score(guards, menu, positives)
            result = cache[guards]
            identified += len(guards) == 1 and result["wrong"] == 0
            merged.update(result)
        curves.append(dict(additional_budget=budget, identified_correct=int(identified),
                           evaluated_selector_runs=len(fits), heldout_totals=dict(merged)))
    # Median first time the verified cumulative identification curve reaches 50%.
    median = next((c["additional_budget"] for c in curves
                   if 2 * c["identified_correct"] >= len(fits)), None)
    return dict(curve=curves, median_queries_to_identification=median,
                censored_at_budget=len(fits) - curves[-1]["identified_correct"])


def run_task(trace, name, step, repetitions, directory):
    index = int(np.flatnonzero(trace.steps == step).item())
    before = trace.inventory[index]
    front = trace.neighbors[index, :1]
    action, material = int(trace.actions[index]), int(front[0])
    effect = EditSignature.from_example(before, front, trace.next_inventory[index],
                                        trace.next_neighbors[index, :1])
    menu = menus(before)
    oracle = []
    for seed in QUERY_WORLDS:
        batch = generate_encounters(seed, material, menu)
        oracle.append(classify(batch, effect, action))
    np.savez_compressed(directory / f"{name}_query_pool.npz", inventory=menu,
                        world=QUERY_WORLDS, outcome=np.asarray(oracle))
    histories = {"active": [], "random": []}
    with (directory / f"{name}_queries.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("selector", "replicate", "query_world", "query_number", "mask_id",
                         "joint_edit", "surviving_guards"))
        for repetition in range(repetitions):
            world_index = repetition % len(oracle)
            for method, fits in histories.items():
                rng = np.random.default_rng(59300 + repetition)
                stages, observations = search(before, menu, method, rng, oracle[world_index].__getitem__)
                fits.append(stages)
                for j, (mask, label) in enumerate(observations, start=1):
                    writer.writerow((method, repetition, QUERY_WORLDS[world_index], j, mask,
                                     int(label), len(stages[j])))

    # A separate live run sends only the selected inventory to the simulator.
    def query_live(mask):
        observed = generate_encounters(48200, material, menu[mask:mask+1])
        return classify(observed, effect, action)[0]

    stages, observations = search(before, menu, "active", np.random.default_rng(59400), query_live)
    live = [dict(mask=mask, occupied_slots=np.flatnonzero(menu[mask]).tolist(),
                 joint_edit=label, remaining_guards=len(stages[j]))
            for j, (mask, label) in enumerate(observations, start=1)]
    worlds, positives = heldout_table(material, before, action, effect, menu,
                                      directory / f"{name}_heldout.npz")
    methods = {method: summarize(fits, menu, positives) for method, fits in histories.items()}
    last = stages[-1]
    live_score = score(last, menu, positives)
    confirmed_guard = list(last[0]) if len(last) == 1 and live_score["wrong"] == 0 else None
    paired = Counter()
    for a, b in zip(histories["active"], histories["random"]):
        verified = []
        for stages_at_fit in (a, b):
            at_four = stages_at_fit[min(PRIMARY_BUDGET, len(stages_at_fit)-1)]
            verified.append(len(at_four) == 1 and score(at_four, menu, positives)["wrong"] == 0)
        paired[{(True, True): "both", (True, False): "active_only",
                (False, True): "random_only", (False, False): "neither"}[tuple(verified)]] += 1
    return dict(
        source_step=step, action=action, front=material, initial_inventory=before.tolist(),
        effect_inventory_delta=effect.inventory_delta, effect_front_after=effect.tile_values[0][1],
        initial_candidate_slots=np.flatnonzero(before).tolist(),
        initial_guard_count=len(initial_space(before).remaining),
        eligible_query_settings=len(menu)-1, heldout_worlds=worlds, selectors=methods,
        paired_identification_at_four=dict(paired), live_trace=live, live_heldout=live_score,
        confirmed_guard=confirmed_guard,
        confirmed_guard_names=[INVENTORY_FIELDS[i] for i in confirmed_guard] if confirmed_guard else [],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repetitions", type=int, default=256)
    args = parser.parse_args()
    if args.repetitions <= 0:
        parser.error("repetitions must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_transitions(TRACE)
    tasks = {}
    for name, step in (("stone", 31), ("diamond", 1555)):
        tasks[name] = run_task(data, name, step, args.repetitions, args.output)
        print(name, "guard", tasks[name]["confirmed_guard"], "primary",
              tasks[name]["paired_identification_at_four"], flush=True)
    write_json(args.output / "results.json", dict(repetitions=args.repetitions,
               max_additional_queries=MAX_QUERIES, primary_additional_budget=PRIMARY_BUDGET,
               query_worlds=QUERY_WORLDS, live_world=48200, heldout_worlds=TEST_WORLDS,
               tasks=tasks))


if __name__ == "__main__":
    main()
