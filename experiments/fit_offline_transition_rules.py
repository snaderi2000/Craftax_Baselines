"""Fit anonymous guarded edits on one replay prefix and score two frozen tests."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.offline_rule_metrics import fit_action_baseline, score_predictions
from experiments.offline_transition_data import load_transitions
from models.offline_transition_rules import GuardedEditModel

RUNS = ROOT / "concept_mapping/runs"
TRACE = RUNS / "sru_v3_xyt_14b_world_replays_seed271126/diamond_analysis/episode_trace.npz"
OUTPUT = RUNS / "offline_transition_rules_v1"
FIELD_NAMES = [f"inv{i}" for i in range(12)] + ["ahead", "right", "back", "left"]


def arrays(data, rows):
    return (data.actions[rows], data.inventory[rows], data.neighbors[rows],
            data.next_inventory[rows], data.next_neighbors[rows])


def paired_fields(inventory, terrain):
    return np.column_stack((inventory, terrain))


def describe_trace(path, data):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                **data.diagnostics)


def fit(train):
    start = time.perf_counter()
    model = GuardedEditModel.fit(*train, max_conditions=3)
    return model, time.perf_counter() - start


def score_panel(program, action_model, action_rules, train_contexts, data, rows, panel, writer):
    actions, inventory, terrain, next_inventory, next_terrain = arrays(data, rows)
    current = paired_fields(inventory, terrain)
    actual = paired_fields(next_inventory, next_terrain)
    start = time.perf_counter()
    proposed = paired_fields(*program.predict(actions, inventory, terrain))
    predict_seconds = time.perf_counter() - start
    action_only = action_model.predict(actions, current)
    action_rules_only = paired_fields(*action_rules.predict(actions, inventory, terrain))
    novel = np.array([(a, t) not in train_contexts for a, t in zip(actions, terrain[:, 0])])
    stats = {
        "guarded_rules": score_predictions(actual, proposed, current),
        "action_only": score_predictions(actual, action_only, current),
        "action_only_same_selector": score_predictions(actual, action_rules_only, current),
        "copy": score_predictions(actual, current, current),
        "guarded_predict_seconds": predict_seconds,
        "action_front_unseen_in_training": int(novel.sum()),
        "rows_with_no_predicted_edit": int((proposed == current).all(axis=1).sum()),
        "unseen_context_scores": score_predictions(actual[novel], proposed[novel], current[novel]),
    }
    interesting = ((actual != current) | (proposed != current) | (action_only != current)
                   | (action_rules_only != current))
    step_numbers = data.steps[rows]
    for row, field in zip(*np.nonzero(interesting)):
        writer.writerow((panel, int(step_numbers[row]), actions[row], terrain[row, 0],
                         FIELD_NAMES[field], current[row, field], actual[row, field],
                         proposed[row, field], action_only[row, field], action_rules_only[row, field]))
    return stats


def prefix_probe(data, training_end, independent, final_model):
    """Fixed prefix lengths; evaluate the same example interaction each time."""
    test = arrays(independent, slice(None))
    actions, inv, tiles, actual_inv, actual_tiles = test
    contexts = (actions == 5) & (tiles[:, 0] == 5)
    results = []
    for end in sorted({n for n in (18, 20, 100, 400, training_end) if n <= training_end}):
        train = arrays(data, data.steps < end)
        model = final_model if end == training_end else fit(train)[0]
        train_matches = (train[0] == 5) & (train[2][:, 0] == 5)
        train_both = (train[3][:, 0] == train[1][:, 0] + 1) & (train[4][:, 0] == 2)
        predicted = paired_fields(*model.predict(actions, inv, tiles))
        base, actual = paired_fields(inv, tiles), paired_fields(actual_inv, actual_tiles)
        fields = [0, 12]
        probe_scores = score_predictions(actual[contexts][:, fields], predicted[contexts][:, fields],
                                         base[contexts][:, fields], n_inventory=1)
        off_context = (actions == 5) & ~contexts & (tiles[:, 0] != 2)
        predicts_grass = predicted[:, 12] == 2
        false_grass = (actual[:, 12] != 2) & predicts_grass
        results.append({
            "training_end_exclusive": end, "train_matches": int(train_matches.sum()),
            "train_matches_with_both_effects": int((train_matches & train_both).sum()),
            "independent_matches": int(contexts.sum()), "independent_probe_scores": probe_scores,
            "other_do_with_front_not_already_2": int(off_context.sum()),
            "false_front_to_2_on_those": int((off_context & false_grass).sum()),
            "independent_all_scores": score_predictions(actual, predicted, base),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=TRACE)
    parser.add_argument("--independent", type=Path, default=OUTPUT / "independent_episode_00.npz")
    parser.add_argument("--additional-test", action="append", type=Path, default=[],
                        help="Another complete observation/action replay, scored without refitting")
    parser.add_argument("--training-end", type=int, default=1155, help="Exclusive transition index")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    data = load_transitions(args.trace)
    training = data.steps < args.training_end
    if not training.any() or training.all():
        parser.error("The split must leave transitions in both portions of the first trace.")
    train = arrays(data, training)
    program, fit_seconds = fit(train)
    serialized = json.dumps(program.to_dict(), indent=2, allow_nan=False)
    frozen = GuardedEditModel.from_dict(json.loads(serialized))
    for before, after in zip(program.predict(*train[:3]), frozen.predict(*train[:3])):
        np.testing.assert_array_equal(before, after)
    action_model = fit_action_baseline(train[0], paired_fields(*train[3:]), paired_fields(*train[1:3]))
    action_rules = GuardedEditModel.fit(*train, max_conditions=1)
    contexts = set(zip(train[0], train[2][:, 0]))
    independent = load_transitions(args.independent)
    args.output.mkdir(exist_ok=True, parents=True)
    traces = {"training_episode": describe_trace(args.trace, data),
              "independent_world": describe_trace(args.independent, independent)}
    panels = {}
    with (args.output / "heldout_edits.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("panel", "step", "action", "front_tile", "field", "before",
                         "actual", "guarded_rule", "action_only", "action_only_same_selector"))
        for name, source, subset in (("temporal_suffix", data, ~training),
                                     ("independent_world", independent, slice(None))):
            panels[name] = score_panel(frozen, action_model, action_rules, contexts, source, subset, name, writer)
        for path in args.additional_test:
            name = path.stem
            if name in traces or name in panels:
                parser.error(f"Duplicate panel name {name}")
            source = load_transitions(path)
            traces[name] = describe_trace(path, source)
            panels[name] = score_panel(frozen, action_model, action_rules, contexts, source, slice(None), name, writer)
    metrics = {
        "traces": traces,
        "training_end_exclusive": args.training_end, "training_transitions": int(training.sum()),
        "training_action_front_contexts": len(contexts), "fit_seconds": fit_seconds,
        "training_scores": score_predictions(paired_fields(*train[3:]),
                                             paired_fields(*frozen.predict(*train[:3])),
                                             paired_fields(*train[1:3])),
        "action_only_edits": action_model.edits, "panels": panels,
        "prefix_probe_action5_tile5": prefix_probe(data, args.training_end, independent, frozen),
    }
    (args.output / "model.json").write_text(serialized + "\n")
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    for name, stats in panels.items():
        for method in ("guarded_rules", "action_only", "copy"):
            edits = stats[method]["all"]
            print(name, method, "correct / predicted / actual edits",
                  edits["correct_value"], edits["predicted_events"], edits["true_events"])


if __name__ == "__main__":
    main()
