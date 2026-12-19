"""Compare three frozen action-selection methods on the same 512 Classic episodes."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_early_action_effects import paired_difference


DEFAULT = Path(__file__).resolve().parents[1] / "concept_mapping/runs/ppo_100m_keyed_lookahead"
METHODS = ("sampled", "greedy", "search", "reward_only")
FLAGS = ("collect_diamond", "make_iron_pickaxe", "eat_plant", "all_22", "timeout", "nonlava_death", "lava")


def flag(value):
    if value in ("1", "True"):
        return 1
    if value in ("0", "False"):
        return 0
    raise ValueError(f"Unexpected boolean: {value!r}")


def read(directory, achievements):
    with (directory / "episodes.csv").open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["episode"]))
    if [int(row["episode"]) for row in rows] != list(range(512)):
        raise ValueError(f"Incomplete or duplicated panel in {directory}")
    marks = np.array([[flag(r[a]) for a in achievements] for r in rows])
    data = {key: np.array([flag(r[key]) for r in rows]) for key in FLAGS}
    data.update(achievements=marks.sum(axis=1),
                original_return=np.array([float(r["original_return"]) for r in rows]),
                length=np.array([int(r["length"]) for r in rows]))
    if (len(achievements) != 22 or not np.array_equal(data["all_22"], marks.all(axis=1))
            or (data["length"] <= 0).any() or (data["length"] > 10000).any()
            or not np.isfinite(data["original_return"]).all()):
        raise ValueError(f"Invalid episode output in {directory}")
    return data


def main(root):
    reference = json.loads((root / "sampled/summary.json").read_text())
    if (reference["evaluation_seed"] != 29112953 or reference["episodes"] != 512
            or reference["training_steps"] != 100007936):
        raise ValueError("Reference differs from the 512-world frozen evaluation protocol")
    achievements = sorted(reference["achievement_success_pct"])
    results = {}
    data = {}
    for mode in METHODS:
        summary = json.loads((root / mode / "summary.json").read_text())
        for key in ("checkpoint", "evaluation_seed", "episodes"):
            if summary[key] != reference[key]:
                raise ValueError(f"Mismatched {key} in {mode}")
        vals = read(root / mode, achievements)
        if not np.isclose(vals["original_return"].mean(), summary["mean_original_return"]):
            raise ValueError(f"Return differs between summary and CSV for {mode}")
        data[mode] = vals
        results[mode] = {
            "episodes": len(vals["length"]),
            "counts": {key: int(vals[key].sum()) for key in FLAGS},
            "means": {key: float(v.mean()) for key, v in vals.items()},
            "real_steps": int(vals["length"].sum()),
            "median_episode_length": float(np.median(vals["length"])),
        }
    rng = np.random.default_rng(930054)
    differences = {}
    pairs = [("search", "sampled"), ("search", "greedy"), ("reward_only", "sampled"),
             ("reward_only", "greedy"), ("reward_only", "search")]
    for treatment, baseline in pairs:
        row = {}
        for key in data[treatment]:
            left, right = data[treatment][key], data[baseline][key]
            scale = 100 if key in FLAGS else 1
            result = paired_difference(scale * left, scale * right, rng)
            if key in FLAGS:
                result.update(gained=int(((left == 1) & (right == 0)).sum()),
                              lost=int(((left == 0) & (right == 1)).sum()))
            row[key] = result
        differences[f"{treatment}_minus_{baseline}"] = row
    diagnostics = {}
    for method in ("search", "reward_only"):
        search = json.loads((root / method / "summary.json").read_text())
        if search["first_edge_mismatches"] or search["active_transitions"] != results[method]["real_steps"]:
            raise ValueError("Search root predictions or trajectory lengths disagree with live play")
        diagnostics[method] = {k: search[k] for k in ("search_second_actions", "search_ties", "first_edge_mismatches",
                                                      "active_transitions", "active_imagined_steps", "executed_imagined_steps")}
    report = dict(seed=reference["evaluation_seed"], checkpoint=reference["checkpoint"],
                  episodes=512, arms=results, paired_differences=differences,
                  search_diagnostics=diagnostics, follow_up_condition="reward_only",
                  interval="5,000 paired bootstraps of episode IDs; binary differences in percentage points")
    (root / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, r in results.items():
        print(name, r["means"]["original_return"], r["means"]["achievements"], r["counts"]["collect_diamond"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    main(parser.parse_args().root)
