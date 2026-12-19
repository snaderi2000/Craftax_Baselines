"""Audit split isolation, exact edit scores, and residual errors by action and field."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

DEFAULT = Path(__file__).resolve().parents[1] / "concept_mapping/runs/observable_world_model_v2"


def counts(current, actual, pred):
    truth, called, equal = actual != current, pred != current, actual == pred
    return dict(correct=int((truth & equal).sum()), actual=int(truth.sum()),
                predicted=int(called.sum()), false_edit=int((called & ~truth).sum()),
                wrong_replacement=int((called & truth & ~equal).sum()),
                missed=int((truth & ~called).sum()))


def verify_splits(archive, splits):
    for holdout in archive["worlds"]:
        others = set(archive["worlds"]) - {holdout}
        prev = {w:np.empty(0, dtype=int) for w in others}
        for budget in sorted(archive["samples"]):
            prefix = f"{holdout}_{budget}__"
            found = {k[len(prefix):]:splits[k] for k in splits if k.startswith(prefix)}
            assert set(found) == others and sum(map(len,found.values())) == budget
            for world, selected in found.items():
                assert len(np.unique(selected)) == len(selected)
                assert np.array_equal(prev[world], selected[:len(prev[world])])
                assert ((0 <= selected) & (selected < archive["worlds"][world]["support"]["rows"])).all()
            prev = found


def audit(paths, support):
    arrays = defaultdict(list)
    for path in paths:
        with np.load(path) as data:
            for key in data.files:
                arrays[key].append(data[key])
    joined = {key: np.concatenate(blocks) for key, blocks in arrays.items()}
    current, actual, actions = (joined[k] for k in ("current","target","actions"))
    results = {}
    for method in support:
        pred = joined[method]
        raw = counts(current, actual, pred)
        published = support[method]["all"]
        for left, right in (("actual","true_events"),("predicted","predicted_events"),
                            ("correct","correct_value"),("false_edit","false_triggers"),
                            ("wrong_replacement","wrong_value"),("missed","missed")):
            assert raw[left] == published[right], (method, left)
        expected_f1 = 2*raw["correct"]/(raw["actual"]+raw["predicted"])
        assert np.isclose(expected_f1,published["edit_f1"])
        if method == "v2":
            results["by_action"] = {int(k):counts(current[actions==k],actual[actions==k],pred[actions==k])
                                    for k in np.unique(actions)}
            results["by_field"] = {field:counts(current[:,i],actual[:,i],pred[:,i])
                                   for i,field in enumerate([f"inv{i}" for i in range(12)]
                                                            + ["front","right","back","left"])}
    results["transitions"] = len(current)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT)
    args = parser.parse_args()
    run = args.run
    archive = json.loads((run/"results.json").read_text())
    with np.load(run/"splits.npz") as splits:
        verify_splits(archive,splits)
    residuals = {}
    for budget, score in archive["pooled"].items():
        paths = [run/"predictions"/f"{w}_{budget}.npz" for w in archive["worlds"]]
        residuals[f"archive_{budget}"] = audit(paths, score)
    blind = run/"blind_results.json"
    if blind.is_file():
        result = json.loads(blind.read_text())
        paths = [run/"predictions"/f"blind_{name}.npz" for name in result["panels"]]
        residuals["blind_all"] = audit(paths, result["pooled"])
    (run/"residual_audit.json").write_text(json.dumps(residuals, indent=2)+"\n")


if __name__ == "__main__":
    main()
