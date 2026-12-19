"""Paired comparisons for the frozen PPO planner-interface study and its confirmation."""
import csv
import json
from pathlib import Path

import numpy as np

from compare_early_action_effects import paired_difference
from compare_keyed_lookahead import DEFAULT, FLAGS, flag, read


STUDY = DEFAULT.with_name("ppo_100m_planner_interface")
INCUMBENT = "tree_hard"
CHALLENGERS = ("tree_advice", "rollout_hard", "rollout_advice")
PAIRS = [
    ("rollout_advice", "tree_hard"), ("tree_advice", "tree_hard"),
    ("rollout_hard", "tree_hard"), ("rollout_advice", "tree_advice"),
    ("rollout_advice", "rollout_hard"), ("tree_hard", "greedy"),
    ("rollout_hard", "greedy"), ("tree_advice", "sampled"),
    ("rollout_advice", "sampled"), ("sampled", "greedy"),
]


def estimates(treatment, control, binary):
    results = {}
    for key, a in treatment.items():
        b = control[key]
        scale = 100 if key in binary else 1
        # Share the resampled world indices between outcomes and contrasts.
        result = paired_difference(scale * a, scale * b, np.random.default_rng(930054))
        if key in binary:
            result.update(gained=int((a > b).sum()), lost=int((a < b).sum()))
        results[key] = result
    return results


def compare(directory, seed, arms, comparisons):
    outcomes, summaries = {}, {}
    reference = None
    world_ids = None
    for name in arms:
        path = directory / name
        summary = json.loads((path / "summary.json").read_text())
        if (summary["episodes"], summary["evaluation_seed"], summary["training_steps"]) != (512, seed, 100007936):
            raise ValueError(f"Unexpected evaluation panel or checkpoint for {name}")
        if reference is None:
            reference = summary
        if summary["checkpoint"] != reference["checkpoint"]:
            raise ValueError("Mismatched weights")
        achievements = sorted(reference["achievement_success_pct"])
        v = read(path, achievements)
        with (path / "episodes.csv").open(newline="") as stream:
            rows = sorted(csv.DictReader(stream), key=lambda row: int(row["episode"]))
        for key in achievements:
            v[key] = np.array([flag(row[key]) for row in rows])
            if not np.isclose(v[key].mean() * 100, summary["achievement_success_pct"][key]):
                raise ValueError(f"Achievement count disagrees in {name}: {key}")
        if not np.isclose(v["original_return"].mean(), summary["mean_original_return"]):
            raise ValueError(f"Return disagrees in {name}")
        outcomes[name] = v
        summaries[name] = {
            "means": {key: float(arr.mean()) for key, arr in v.items()},
            "counts": {key: int(v[key].sum()) for key in sorted(set(achievements) | set(FLAGS))},
            "live_steps": int(v["length"].sum()),
            "both_diamond_and_plant": int((v["collect_diamond"] & v["eat_plant"]).sum()),
        }
        if name not in ("sampled", "greedy"):
            ids = [(r["reset_key_0"], r["reset_key_1"], r["initial_observation_sha256"]) for r in rows]
            if world_ids is None:
                world_ids = ids
            if ids != world_ids:
                raise ValueError("Mismatched initial worlds for planners")
            if (summary["critic_bootstrap"] or summary["first_edge_mismatches"] != 0 or
                    summary["active_imagined_steps"] != 39 * summaries[name]["live_steps"]):
                raise ValueError(f"Invalid search cost or predictions for {name}")
            summaries[name]["active_imagined_steps"] = summary["active_imagined_steps"]
            geometry, interface = name.split("_")
            if summary["geometry"] != {"tree": "tree3", "rollout": "rollout13"}[geometry] or summary["interface"] != interface:
                raise ValueError(f"Unexpected planner method in {path}")
            summaries[name]["planning"] = {key: summary[key] for key in (
                "geometry", "interface", "first_edges_checked", "first_edge_mismatches", "search_rank_counts",
                "all_root_scores_equal", "search_ties", "executed_outside_candidates", "sampled_outside_candidates",
                "sampled_proposals_changed", "sampled_strictly_inferior", "executed_imagined_steps",
                "elapsed_seconds", "compile_initialization_seconds",
            ) if key in summary}
    binary = set(achievements) | set(FLAGS)
    effects = {f"{a}_minus_{b}": estimates(outcomes[a], outcomes[b], binary) for a, b in comparisons}
    report = {
        "evaluation_seed": seed, "episodes": 512, "checkpoint": reference["checkpoint"],
        "primary_metric": "original_return", "arms": summaries, "paired_differences": effects,
        "intervals": "5,000 paired world bootstrap resamples, 95% percentile interval, binary differences in percentage points.",
    }
    (directory / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    dev = compare(STUDY, 29112954, ("greedy", "sampled", INCUMBENT, *CHALLENGERS), PAIRS)
    means = {k: v["means"]["original_return"] for k, v in dev["arms"].items()}
    best = max(CHALLENGERS, key=means.get)
    selected = best if means[best] > means[INCUMBENT] else INCUMBENT
    (STUDY / "selection.json").write_text(json.dumps({
        "metric": "original_return", "discovery_seed": 29112954,
        "incumbent": INCUMBENT, "best_challenger": best, "selected": selected, "means": means,
        "confirmation_required": selected != INCUMBENT,
    }, indent=2) + "\n")
    print("Highest-return planner on first panel:", selected, means[selected])
    confirmation = STUDY / "confirmation"
    secondary = "rollout_advice"
    confirm_arms = tuple(dict.fromkeys((INCUMBENT, selected, "greedy", "sampled", secondary)))
    if selected != INCUMBENT and all((confirmation / arm / "summary.json").exists() for arm in confirm_arms):
        pairs = [(selected, INCUMBENT), (INCUMBENT, "greedy"), (selected, "greedy"), (selected, "sampled")]
        if selected != secondary:
            pairs.extend([(secondary, selected), (secondary, INCUMBENT), (secondary, "sampled")])
        result = compare(confirmation, 29112955, confirm_arms, pairs)
        print("Confirmation return difference:", result["paired_differences"][f"{selected}_minus_{INCUMBENT}"]["original_return"])
