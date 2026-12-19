"""Compare joint-effect synthesis and independent edits on identical archived transitions."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.fit_state_edit_program import OUT as DATA, read, summarize
from models.induced_state_edits import StateEditProgram
from models.joint_state_edits import JointStateEditProgram

OUT = DATA.parent / "induced_joint_state_edits_v1"


def evaluate():
    train, test = (sorted((DATA / "episodes" / split).glob("*.npz")) for split in ("train", "test"))
    assert len(train) == len(test) == 12 and not {p.stem for p in train} & {p.stem for p in test}
    background = StateEditProgram(json.loads((DATA / "program_12_worlds.json").read_text()))
    old, actions, new = read(train)
    joint = JointStateEditProgram.fit(background, old, actions, new)
    OUT.mkdir(exist_ok=True)
    program = OUT / "program.json"
    program.write_text(json.dumps(joint.code, separators=(",", ":")) + "\n")
    joint = JointStateEditProgram(json.loads(program.read_text()))
    results = {"train_transitions": len(actions), "train_worlds": [p.stem for p in train],
               "test_worlds": [p.stem for p in test]}
    del old, actions, new
    old, actions, new = read(test)
    base = background.predict_batch(old, actions)
    pred, choices = joint.predict_batch(old, actions, trace=True)
    chosen = choices[0]
    focal = joint.code["groups"][0]
    inv = [k for k in old if k.startswith("inventory/")]
    fields = [*inv, "achievements", "map"]

    def same(a, b, keys):
        return np.logical_and.reduce([(a[k] == b[k]).reshape(len(actions), -1).all(axis=1) for k in keys])

    coupled = ~same(old, new, inv) & ~same(old, new, ["map"])
    exact = {}
    focal_program = JointStateEditProgram({**joint.code, "groups": [focal]})
    focal_prediction = focal_program.predict_batch(old, actions)
    for name, model in [("independent", base), ("focal_only", focal_prediction), ("joint", pred)]:
        detail = summarize(old, actions, new, model)
        exact[name] = same(model, new, fields)
        detail.update(exact_inventory_achievements_terrain=int(exact[name].sum()),
                      exact_on_coupled=int(np.sum(coupled & exact[name])))
        results[name] = detail
    results["true_inventory_and_terrain_transitions"] = int(coupled.sum())
    results["paired_on_coupled_by_world"] = []
    offset = 0
    for path in test:
        with np.load(path) as data:
            size = len(data["actions"])
        s = slice(offset, offset + size)
        win = coupled[s] & exact["joint"][s] & ~exact["independent"][s]
        loss = coupled[s] & ~exact["joint"][s] & exact["independent"][s]
        results["paired_on_coupled_by_world"].append([path.stem, int(win.sum()), int(loss.sum())])
        offset += size
    widths = np.zeros(len(actions), dtype=int)
    for action, arm in focal["arms"].items():
        for i, patch in enumerate(arm["patches"], 1):
            widths[(actions == int(action)) & (chosen == i)] = len(patch)
    results["bundle_with_multiple_writes_selected"] = int((widths >= 2).sum())
    example_candidates = np.flatnonzero(coupled & exact["joint"] & ~exact["independent"] & (widths >= 2))
    results["additional_groups"] = [
        dict(layout=g["layout"], selected_on=int(np.count_nonzero(picks)))
        for g, picks in zip(joint.code["groups"][1:], choices[1:])
    ]
    checks = [0, len(actions) - 1]
    if len(example_candidates):
        i = int(example_candidates[0])
        checks.append(i)
        a = str(int(actions[i]))
        patch = focal["arms"][a]["patches"][chosen[i] - 1]
        ofs = 0
        for path in test:
            with np.load(path) as data:
                size = len(data["actions"])
            if i < ofs + size:
                break
            ofs += size
        results["example"] = dict(world=path.stem, step=i-ofs, action=a,
                                  patch=[[focal["layout"][j], op, v] for j, op, v in patch])
    for i in checks:
        result = joint.step({k: v[i] for k, v in old.items()}, int(actions[i]))
        assert all(np.array_equal(result[k], v[i]) for k, v in pred.items())
    (OUT / "scores.json").write_text(json.dumps(results, indent=2) + "\n")
    for k in ("independent", "joint"):
        print(k, {n: results[k][n] for n in ("excluding_rng", "exact_inventory_achievements_terrain", "exact_on_coupled")})
    print("coupled", int(coupled.sum()), "example", results.get("example"))


if __name__ == "__main__":
    evaluate()
