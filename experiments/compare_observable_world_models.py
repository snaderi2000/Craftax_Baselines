"""Paired whole-world comparison and independent evaluation of local edit programs."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.offline_rule_metrics import ActionBaseline, fit_action_baseline, score_predictions
from experiments.world_model_replay_panels import STATUS_FIELDS, load_replay_panel, load_replay_panels
from models.observable_edit_rules import ObservableEditModel
from models.offline_transition_rules import GuardedEditModel
from models.observable_prerequisite_filter import PrerequisiteFilter

OUTPUT = ROOT / "concept_mapping/runs/observable_world_model_v2"
SEEDS = {"14b_ep0": 68411, "14b_ep1": 68412, "5b_ep0": 68413, "5b_ep1": 68414}
BUDGETS = (1000, 5000, 10000)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def pack(p):
    return p.actions, p.inventory, p.neighbors, p.next_inventory, p.next_neighbors, p.status


def merge(data, subsets):
    parts = [[col[ix] for col in pack(data[world])] for world, ix in subsets.items()]
    return tuple(np.concatenate(col) for col in zip(*parts))


def train_splits(data, excluded):
    # Sort by within-world rank first, then stable world ID. This deals every
    # active world one sample per round and skips exhausted shorter episodes.
    others = [w for w in sorted(data) if w != excluded]
    perms = [np.random.default_rng(SEEDS[w]).permutation(len(data[w].actions)) for w in others]
    which = np.repeat(np.arange(len(others)), [len(p) for p in perms])
    ranks = np.concatenate([np.arange(len(p)) for p in perms])
    interleaved = np.lexsort((which, ranks))
    ix = np.concatenate(perms)
    for budget in BUDGETS:
        if len(ix) < budget:
            raise ValueError("Insufficient training data for requested budget")
        order = interleaved[:budget]
        yield budget, {w: ix[order[which[order] == i]] for i, w in enumerate(others)}


def fields(d):
    return np.column_stack(d[1:3]), np.column_stack(d[3:5])


def action_support(d):
    a, inv, tile, after, _, status = d
    return dict(rows=len(a), stone_interactions=int(((a == 5) & (tile[:, 0] == 4)).sum()),
                asleep_rows=int((status[:, 5] == 1).sum()),
                diamond_gains=int((after[:, 4] > inv[:, 4]).sum()),
                tool_gains=[int((after[:, i] > inv[:, i]).sum()) for i in (6, 7, 8)],
                craft_actions=int((a >= 11).sum()))


def save_fits(d, directory, prefix):
    current, target = fields(d)
    baseline = fit_action_baseline(d[0], target, current)
    dump(directory / f"{prefix}_action_only.json", baseline.edits)
    timings = {}
    for name in ("v1", "v2_no_status", "v2"):
        start = time.perf_counter()
        if name == "v1":
            model = GuardedEditModel.fit(*d[:5])
        else:
            status = d[5] if name == "v2" else d[5][:, :0]
            model = ObservableEditModel.fit(*d[:5], status=status, max_conditions=4)
        seconds = time.perf_counter() - start
        dump(directory / f"{prefix}_{name}.json", model.to_dict())
        timings[name] = dict(rules=len(model.rules), fit_seconds=seconds)
    return timings


def load_fits(directory, prefix):
    def payload(name):
        return json.loads((directory / f"{prefix}_{name}.json").read_text())
    edits = {int(a): {int(f): v for f,v in group.items()} for a,group in payload("action_only").items()}
    return dict(action_only=ActionBaseline(16,12,edits),
                v1=GuardedEditModel.from_dict(payload("v1")),
                v2_no_status=ObservableEditModel.from_dict(payload("v2_no_status")),
                v2=ObservableEditModel.from_dict(payload("v2")))


def predictions(d, models):
    current, _ = fields(d)
    return dict(copy=current, action_only=models["action_only"].predict(d[0], current),
                v1=np.column_stack(models["v1"].predict(*d[:3])),
                v2_no_status=np.column_stack(models["v2_no_status"].predict(*d[:3],status=d[5][:, :0])),
                v2=np.column_stack(models["v2"].predict(*d[:3],status=d[5])))


def evaluate(d, preds):
    current, target = fields(d)
    output = {}
    stone = (d[0] == 5) & (d[2][:,0] == 4)
    for name, pred in preds.items():
        scores = score_predictions(target, pred, current)
        for label, rows in (("crafting", d[0] >= 11), ("ordinary_interaction", d[0] == 5)):
            scores[label] = score_predictions(target[rows], pred[rows], current[rows])["all"]
        scores["stone_joint"] = {}
        for key, mask in (("all",stone), ("sleep",stone & (d[5][:,5] == 1)),
                          ("awake_full",stone & (d[5][:,5] == 0) & (d[1][:,1] == 9)),
                          ("awake_room",stone & (d[5][:,5] == 0) & (d[1][:,1] < 9))):
            correct = (pred[mask,1] == target[mask,1]) & (pred[mask,12] == target[mask,12])
            scores["stone_joint"][key] = dict(correct=int(correct.sum()),rows=len(correct))
        output[name] = scores
    return output


def pooled(records):
    ds, ps = zip(*records)
    merged = tuple(np.concatenate(group) for group in zip(*ds))
    preds = {name: np.concatenate([part[name] for part in ps]) for name in ps[0]}
    return evaluate(merged, preds)


def save_predictions(path, d, preds):
    current, target = fields(d)
    np.savez_compressed(path, current=current.astype(np.int16), target=target.astype(np.int16),
                        actions=d[0], status=d[5].astype(np.int8),
                        **{k:v.astype(np.int16) for k,v in preds.items()})


def compare_archive(out):
    data = load_replay_panels(out / "full_14b_ep1.npz")
    models_dir = out / "models"
    models_dir.mkdir(exist_ok=True, parents=True)
    (out / "predictions").mkdir(exist_ok=True)
    folds, splits = {}, {}
    records = {b: [] for b in BUDGETS}
    for heldout, panel in data.items():
        test = pack(panel)
        folds[heldout] = {}
        for budget, subsets in train_splits(data, heldout):
            prefix = f"{heldout}_{budget}"
            for w, ids in subsets.items():
                panel_steps = data[w].steps[ids]
                if len(np.unique(panel_steps)) != len(ids):
                    raise ValueError("Duplicate trial within a training sample")
                splits[f"{prefix}__{w}"] = panel_steps
            train = merge(data, subsets)
            fit = save_fits(train, models_dir, prefix)
            pred = predictions(test, load_fits(models_dir, prefix))
            records[budget].append((test, pred))
            scores = evaluate(test, pred)
            folds[heldout][budget] = dict(used={w:len(x) for w,x in subsets.items()},
                                          support=action_support(train), fits=fit, scores=scores)
            save_predictions(out / "predictions" / f"{prefix}.npz", test, pred)
            print(prefix, "edit F1 V1 / V2", scores["v1"]["all"]["edit_f1"],
                  scores["v2"]["all"]["edit_f1"], flush=True)
    np.savez_compressed(out / "splits.npz", **splits)
    # Refit on all four archival worlds once for prospective use.
    all_data = merge(data, {w:slice(None) for w in data})
    final = save_fits(all_data, models_dir, "all")
    fitted_names = ["all_action_only", *(f"all_{name}" for name in final)]
    report = dict(status_fields=STATUS_FIELDS, samples=list(BUDGETS),
                  worlds={w:{"source":str(d.source.relative_to(ROOT)),
                        "sha256":hashlib.sha256(d.source.read_bytes()).hexdigest(),
                        "diagnostics":d.diagnostics,"support":action_support(pack(d))}
                        for w,d in data.items()}, folds=folds, pooled={b:pooled(rs) for b,rs in records.items()},
                  final=dict(rows=len(all_data[0]), fits=final, support=action_support(all_data),
                             sha256={name: hashlib.sha256((models_dir / f"{name}.json").read_bytes()).hexdigest()
                                     for name in sorted(fitted_names)}))
    dump(out / "results.json", report)


def blind(out, traces):
    saved = json.loads((out / "results.json").read_text())["final"]["sha256"]
    for name, digest in saved.items():
        if hashlib.sha256((out / "models" / f"{name}.json").read_bytes()).hexdigest() != digest:
            raise ValueError("Frozen model changed")
    models = load_fits(out / "models", "all")
    secondary = json.loads((out / "models/all_prerequisites.json").read_text())
    if secondary["base_sha256"] != saved["all_v2"]:
        raise ValueError("Prerequisite filter refers to a different passive model")
    constraint = PrerequisiteFilter.from_dict(secondary)
    if len({p.resolve() for p in traces}) != len(traces):
        raise ValueError("Duplicate held-out replay")
    records, panels = [], {}
    for path in traces:
        data = load_replay_panel(path)
        d = pack(data)
        pred = predictions(d, models)
        enriched = constraint.apply(*d[:3], pred["v2"][:,:12], pred["v2"][:,12:])
        pred["v2_with_prerequisites"] = np.column_stack(enriched)
        scores = evaluate(d, pred)
        panels[path.stem] = dict(rows=len(d[0]), scores=scores, support=action_support(d),
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        save_predictions(out / "predictions" / f"blind_{path.stem}.npz", d, pred)
        records.append((d,pred))
    digest = hashlib.sha256((out / "models/all_prerequisites.json").read_bytes()).hexdigest()
    dump(out / "blind_results.json", dict(frozen_sha256=saved, prerequisite_sha256=digest,
                                          panels=panels, pooled=pooled(records)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--blind", type=Path, nargs="+", help="Only evaluate previously frozen models")
    group.add_argument("--freeze-prerequisites", action="store_true",
                       help="Attach previously learned intervention evidence to an already frozen V2")
    args = parser.parse_args()
    if args.freeze_prerequisites:
        path = ROOT / "concept_mapping/runs/active_mining_prerequisites_v1/results.json"
        base = args.output / "models/all_v2.json"
        constraint = PrerequisiteFilter.from_experiment(json.loads(path.read_text()),
                        source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        base_sha256=hashlib.sha256(base.read_bytes()).hexdigest())
        dump(args.output / "models/all_prerequisites.json", constraint.to_dict())
    elif args.blind:
        blind(args.output, args.blind)
    else:
        compare_archive(args.output)


if __name__ == "__main__":
    main()
