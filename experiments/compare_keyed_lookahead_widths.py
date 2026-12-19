"""Compare the saved 512-world trajectories from the three search widths."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from compare_early_action_effects import paired_difference
from compare_keyed_lookahead import DEFAULT as PREVIOUS
from compare_keyed_lookahead import FLAGS, flag, read


STUDY = PREVIOUS.with_name("ppo_100m_keyed_lookahead_width")
PAIRS = (
    ("top4", "top3"), ("top4", "top2"), ("top3", "top2"),
    ("top4", "greedy"), ("top3", "greedy"), ("top4", "sampled"), ("top3", "sampled"),
)


def compare(root, previous):
    directories = {
        "sampled": previous / "sampled", "greedy": previous / "greedy",
        "top2": previous / "reward_only", "top3": root / "top3", "top4": root / "top4",
    }
    reference = json.loads((directories["top2"] / "summary.json").read_text())
    if (reference["episodes"], reference["training_steps"], reference["evaluation_seed"]) != (
            512, 100007936, 29112953):
        raise ValueError("Unexpected reference panel or checkpoint")
    achievements = sorted(reference["achievement_success_pct"])
    data, arms = {}, {}
    reset_identity = None
    for method, directory in directories.items():
        summary = json.loads((directory / "summary.json").read_text())
        for key in ("checkpoint", "training_steps", "episodes", "evaluation_seed"):
            if summary[key] != reference[key]:
                raise ValueError(f"{method} disagrees on {key}")
        with (directory / "episodes.csv").open(newline="") as stream:
            rows = sorted(csv.DictReader(stream), key=lambda row: int(row["episode"]))
        values = read(directory, achievements)
        if not np.isclose(values["original_return"].mean(), summary["mean_original_return"]):
            raise ValueError(f"Invalid return summary for {method}")
        for achievement in achievements:
            flags = np.array([flag(r[achievement]) for r in rows])
            if not np.isclose(flags.mean() * 100, summary["achievement_success_pct"][achievement]):
                raise ValueError(f"Invalid {achievement} summary for {method}")
            values[achievement] = flags
        data[method] = values
        arms[method] = {
            "means": {k: float(v.mean()) for k, v in values.items()},
            "counts": {k: int(values[k].sum()) for k in (*achievements, *FLAGS)},
            "live_steps": int(values["length"].sum()),
        }
        if method.startswith("top"):
            width = int(method[-1])
            keys = [(r["reset_key_0"], r["reset_key_1"], r["initial_observation_sha256"]) for r in rows]
            if reset_identity is None:
                reset_identity = keys
            if keys != reset_identity:
                raise ValueError(f"Initial worlds differ for {method}")
            edges = width + width**2 + width**3
            if (summary["critic_bootstrap"] or summary["first_edge_mismatches"]
                    or summary["active_imagined_steps"] != edges * arms[method]["live_steps"]):
                raise ValueError(f"Invalid search trajectory for {method}")
            ranks = summary.get("search_rank_counts")
            if ranks is None and width == 2:
                second = summary["search_second_actions"]
                ranks = [arms[method]["live_steps"] - second, second]
            if len(ranks) != width or sum(ranks) != arms[method]["live_steps"]:
                raise ValueError(f"Incomplete root action counts for {method}")
            arms[method]["search"] = {
                "width": width, "rank_counts": ranks, "tied_best_roots": summary["search_ties"],
                "better_than_restricted_actions": summary.get("better_than_restricted_actions", {}),
            }
            arms[method]["imagined_steps"] = summary["active_imagined_steps"]
            arms[method]["executed_imagined_steps"] = summary["executed_imagined_steps"]

    differences = {}
    binary_metrics = set(achievements) | set(FLAGS)
    for left, right in PAIRS:
        estimates = {}
        for key, a in data[left].items():
            b = data[right][key]
            scale = 100 if key in binary_metrics else 1
            # Reuse resampled world IDs across metrics and comparisons.
            result = paired_difference(a * scale, b * scale, np.random.default_rng(930054))
            if key in binary_metrics:
                result.update(gained=int(np.sum(a > b)), lost=int(np.sum(a < b)))
            estimates[key] = result
        differences[f"{left}_minus_{right}"] = estimates
    output = {
        "episodes": 512, "evaluation_seed": reference["evaluation_seed"],
        "checkpoint": reference["checkpoint"], "primary_comparison": "top4_minus_top3.original_return",
        "intervals": "5,000 paired world bootstraps, 95% unadjusted percentile intervals; binary effects in percentage points",
        "arms": arms, "paired_differences": differences,
    }
    (root / "comparison.json").write_text(json.dumps(output, indent=2) + "\n")
    for method, arm in arms.items():
        print(method, arm["means"]["original_return"], arm["counts"]["collect_diamond"], arm["counts"]["all_22"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=STUDY)
    parser.add_argument("--previous", type=Path, default=PREVIOUS)
    args = parser.parse_args()
    compare(args.root, args.previous)
