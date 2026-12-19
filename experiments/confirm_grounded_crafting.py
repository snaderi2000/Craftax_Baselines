"""Freeze historical crafting operators, then confirm on 12 reserved Craftax worlds.

Run experiments/confirm_grounded_crafting.py --freeze before opening the new
worlds, then rerun without --freeze after the confirmation manifest is complete.
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.compare_observable_world_models import OUTPUT, dump, fields, load_fits, pack
from experiments.mining_behavior_recipes import RING
from experiments.offline_rule_metrics import score_predictions
from experiments.world_model_replay_panels import load_replay_panel
from models.grounded_crafting_edits import CraftingEdits
from models.observable_prerequisite_filter import PrerequisiteFilter


OPERATOR_SOURCE = OUTPUT.parent / "rule_guided_mining_v1/operators.json"
SEEDS = range(525900, 525912)
V1, BASE, ENRICHED = "v1", "v2_with_prerequisites", "v2_with_prerequisites_and_crafting"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze(out):
    raw = OPERATOR_SOURCE.read_bytes()
    craft = CraftingEdits.from_experiment(json.loads(raw), source_sha256=hashlib.sha256(raw).hexdigest())
    bound = craft.to_dict()
    bound["base_sha256"] = sha(out / "models/all_v2.json")
    bound["mining_prerequisites_sha256"] = sha(out / "models/all_prerequisites.json")
    path = out / "models/all_crafting.json"
    if path.exists():
        if json.loads(path.read_bytes()) != json.loads(json.dumps(bound)):
            raise ValueError("Existing crafting freeze differs; use a new confirmation run")
    else:
        dump(path, bound)
    print("Frozen crafting model", sha(path), flush=True)


def gains(truth, proposal):
    return dict(true_positive=int((truth & proposal).sum()),
                false_positive=int((~truth & proposal).sum()),
                false_negative=int((truth & ~proposal).sum()),
                true_negative=int((~truth & ~proposal).sum()))


def measure(actions, current, actual, preds, bound_actions):
    scores = {}
    craft = actions >= 11
    bound = np.isin(actions, bound_actions)
    for model, pred in preds.items():
        record = dict(overall=score_predictions(actual, pred, current))
        record["predictions_sha256_le_i4"] = hashlib.sha256(pred.astype("<i4").tobytes()).hexdigest()
        record["crafting"] = {}
        groups = {"all_craft": craft, "grounded_actions": bound, "other_craft": craft & ~bound}
        for label, rows in groups.items():
            record["crafting"][label] = score_predictions(actual[rows], pred[rows], current[rows])
        record["tool_gains_by_action_and_slot"] = {}
        for action in range(11, 17):
            mask = actions == action
            group = {}
            for slot in range(6, 12):
                truth = actual[mask, slot] > current[mask, slot]
                proposed = pred[mask, slot] > current[mask, slot]
                if truth.any() or proposed.any() or slot == action - 5:
                    group[str(slot)] = gains(truth, proposed)
            record["tool_gains_by_action_and_slot"][str(action)] = dict(rows=int(mask.sum()), slots=group)
        scores[model] = record
    changed = preds[BASE] != preds[ENRICHED]
    delta = dict(all_changed_fields=int(changed.sum()), all_changed_rows=int(changed.any(1).sum()),
                 noncraft_changed_fields=int(changed[~craft].sum()),
                 ungrounded_action_changed_fields=int(changed[~bound].sum()),
                 terrain_changed_fields=int(changed[:, 12:].sum()))
    if any(delta[key] for key in ("noncraft_changed_fields", "ungrounded_action_changed_fields",
                                  "terrain_changed_fields")):
        raise ValueError("Crafting changed fields outside its declared scope")
    scores["change_from_frozen_base"] = delta
    return scores


def changed_slots(before, after):
    return {str(i): int(after[i] - before[i]) for i in np.flatnonzero(before[:12] != after[:12])}


def examine(path, models, mining, crafting, bound_actions, seed):
    data = load_replay_panel(path)
    a, inv, tiles, ni, nt, status = pack(data)
    with np.load(path, allow_pickle=False) as trace:
        obs = trace["obs"]
        channels = obs[:-1, :1323].reshape(-1, 7, 9, 21)
        ring = channels[:, 3+RING[:, 0], 4+RING[:, 1], :17].argmax(-1)[data.steps]
    pred1 = models["v1"].predict(a, inv, tiles)
    base_inv, base_tiles = mining.apply(a, inv, tiles, *models["v2"].predict(a, inv, tiles, status=status))
    craft_inv = crafting.apply(a, inv, ring, status, base_inv.copy())
    current, actual = fields(pack(data))
    preds = {V1: np.column_stack(pred1), BASE: np.column_stack((base_inv, base_tiles)),
             ENRICHED: np.column_stack((craft_inv, base_tiles))}
    rows = (a >= 11) & (((actual != current).any(1)) | ((preds[BASE] != preds[ENRICHED]).any(1)))
    examples = [dict(seed=seed, step=int(data.steps[i]), action=int(a[i]), asleep=int(status[i, 5]),
                     actual=changed_slots(current[i], actual[i]), base=changed_slots(current[i], preds[BASE][i]),
                     enriched=changed_slots(current[i], preds[ENRICHED][i])) for i in np.flatnonzero(rows)]
    return (a, current, actual, preds), examples


def confirm(out):
    directory = out / "models"
    craft_file = directory / "all_crafting.json"
    frozen = json.loads(craft_file.read_bytes())
    digests = {name: sha(directory / f"all_{name}.json")
               for name in ("v1", "v2", "prerequisites", "crafting")}
    saved = json.loads((out / "results.json").read_bytes())["final"]["sha256"]
    if (frozen["source_sha256"] != sha(OPERATOR_SOURCE) or frozen["base_sha256"] != digests["v2"]
            or frozen["mining_prerequisites_sha256"] != digests["prerequisites"]
            or any(saved[f"all_{name}"] != digests[name] for name in ("v1", "v2"))):
        raise ValueError("A source or base model differs from its frozen version")
    crafting = CraftingEdits.from_dict(frozen)
    mining = PrerequisiteFilter.from_dict(json.loads((directory / "all_prerequisites.json").read_bytes()))
    models = load_fits(directory, "all")
    bound_actions = sorted(rule["action"] for rule in json.loads(OPERATOR_SOURCE.read_bytes())["crafting"].values())
    capture = out / "confirmation_replays"
    manifest = json.loads((capture / "manifest.json").read_bytes())
    listed = manifest["games"]
    if sorted(game["seed"] for game in listed) != list(SEEDS):
        raise ValueError("Confirmation requires exactly the twelve reserved world seeds")
    panels, records, evidence = {}, [], []
    for game in sorted(listed, key=lambda g: g["seed"]):
        seed = game["seed"]
        path = capture / f"seed_{seed}.npz"
        if (game["path"] != path.name or game["sha256"] != sha(path)):
            raise ValueError(f"Confirmation world {seed} disagrees with the capture manifest")
        record, examples = examine(path, models, mining, crafting, bound_actions, seed)
        if len(record[0]) != game["steps"]:
            raise ValueError("Confirmation replay lost a transition")
        records.append(record)
        evidence.extend(examples)
        panels[str(seed)] = dict(rows=len(record[0]), sha256=game["sha256"],
                                 scores=measure(*record, bound_actions))
    actions = np.concatenate([r[0] for r in records])
    current = np.concatenate([r[1] for r in records])
    actual = np.concatenate([r[2] for r in records])
    preds = {k: np.concatenate([r[3][k] for r in records]) for k in records[0][3]}
    pooled = measure(actions, current, actual, preds, bound_actions)
    dump(out / "confirmation_results.json", dict(
        seeds=list(SEEDS), rows=len(actions), frozen_sha256=digests,
        capture_manifest_sha256=sha(capture / "manifest.json"), grounded_actions=bound_actions,
        evidence_definition="Every crafting action with an observed edit or a prediction changed by "
                            "the crafting module. Deltas list inventory slots, and tool gain counts use "
                            "increased counts in slots 6 through 11.",
        panels=panels, pooled=pooled, crafting_evidence=evidence))
    for name in preds:
        print(name, "all/craft edit F1", pooled[name]["overall"]["all"]["edit_f1"],
              pooled[name]["crafting"]["all_craft"]["all"]["edit_f1"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--freeze", action="store_true", help="Freeze the recipe bindings before scoring")
    args = parser.parse_args()
    if args.freeze:
        freeze(args.output)
    else:
        confirm(args.output)


if __name__ == "__main__":
    main()
