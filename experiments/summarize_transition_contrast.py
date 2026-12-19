"""Compare each transition-auxiliary PPO run to its matched vanilla PPO control."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time


MILESTONES = {"25M": "evaluation_25m", "50M": "evaluation_50m", "100M": "evaluation_wallclock"}
EXPECTED_STEPS = {"25M": 25034752, "50M": 50003968, "100M": 100007936}
METRICS = ("all_22_pct", "mean_achievements", "collect_diamond_pct", "eat_plant_pct")
PAIR_SETTINGS = ("training_seed", "training_steps", "evaluation_seed", "temperature", "trials_per_world", "maps")


def read_evaluation(directory, training_seed):
    report = json.loads((directory / "summary.json").read_text())
    if report["training_seed"] != training_seed:
        raise ValueError(f"Unexpected training seed in {directory}")
    with (directory / "episodes.csv").open() as stream:
        episodes = list(csv.DictReader(stream))
    panel = [(row["episode"], row.get("world_seed"), row.get("attempt")) for row in episodes]
    if len(panel) != report["episodes"] or len(set(panel)) != len(panel):
        raise ValueError(f"Incomplete or duplicate evaluation episodes in {directory}")
    wins = sum(row["all_22"] == "True" for row in episodes)
    rates = report["achievement_success_pct"]
    return panel, tuple(report[k] for k in PAIR_SETTINGS), {
        "wins": wins,
        "all_22_pct": 100 * wins / len(panel),
        "mean_achievements": report["mean_achievements"],
        "collect_diamond_pct": rates["collect_diamond"],
        "eat_plant_pct": rates["eat_plant"],
    }


def compare(root):
    results = {}
    for label, milestone in MILESTONES.items():
        pairs = []
        for seed in (101, 102, 103, 104):
            paths = [root / f"{arm}_seed{seed}" / "mlp" / milestone for arm in ("control", "contrast")]
            if not all((path / "summary.json").is_file() for path in paths):
                continue
            control, contrast = [read_evaluation(path, seed) for path in paths]
            if control[:2] != contrast[:2]:
                raise ValueError(f"The evaluation settings or world panels differ for seed {seed} at {label}")
            count = len(control[0])
            expected = 1024 if label == "100M" else 256
            if count != expected:
                raise ValueError(f"Expected {expected} episodes for seed {seed} at {label}, found {count}")
            if control[1][1] != EXPECTED_STEPS[label]:
                raise ValueError(f"Unexpected checkpoint at {label} for seed {seed}: {control[1][1]}")
            delta = {k: contrast[2][k] - control[2][k] for k in METRICS}
            pairs.append(dict(seed=seed, episodes=count, steps=control[1][1], control=control[2],
                              contrast=contrast[2], delta=delta))
        if pairs:
            results[label] = {
                "pairs": pairs,
                "means": {arm: {k: mean(p[arm][k] for p in pairs) for k in METRICS}
                          for arm in ("control", "contrast", "delta")},
            }
    return results


def format_report(results):
    lines = ["# Transition discrimination and PPO", "",
             "Each row averages equally across completed training-seed pairs. Each policy gets one attempt per world. "
             "Within a pair, both arms see the same evaluation seeds and use the same action temperature.", "",
             "| Budget | Training pairs | Arm | All 22 | Mean achievements | Diamond | Ate plant |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    for label, result in results.items():
        for arm, title in (("control", "PPO"), ("contrast", "PPO + transition loss")):
            m = result["means"][arm]
            lines.append(f"| {label} | {len(result['pairs'])}/4 | {title} | {m['all_22_pct']:.2f}% | "
                         f"{m['mean_achievements']:.2f} | {m['collect_diamond_pct']:.2f}% | {m['eat_plant_pct']:.2f}% |")
    if not results:
        lines += ["", "Waiting for the first matched evaluation pair."]
    else:
        lines += ["", "## Paired differences", "", "Differences are auxiliary PPO minus control. "
                  "The same evaluation worlds recur across training seeds.", "",
                  "| Budget | Training seed | All 22 wins, PPO → auxiliary | Mean achievements Δ | Diamond Δ | Ate plant Δ |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for label, result in results.items():
            for p in result["pairs"]:
                d = p["delta"]
                lines.append(f"| {label} | {p['seed']} | {p['control']['wins']} → {p['contrast']['wins']} of {p['episodes']} | "
                             f"{d['mean_achievements']:+.2f} | {d['collect_diamond_pct']:+.2f} pp | {d['eat_plant_pct']:+.2f} pp |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--watch", action="store_true", help="Update the report as matched evaluations finish.")
    parser.add_argument("--diagnose", action="store_true", help="Run the CPU dynamics diagnostic after final evaluations.")
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error(f"Study directory does not exist: {args.root}")
    seen = None
    while True:
        reports = sorted(args.root.glob("*_seed*/mlp/evaluation_*/summary.json"))
        signature = [(p, p.stat().st_mtime_ns) for p in reports]
        if signature != seen:
            results = compare(args.root)
            outputs = {"comparison.json": json.dumps(results, indent=2) + "\n", "comparison.md": format_report(results)}
            for name, content in outputs.items():
                path = args.root / name
                tmp = path.with_suffix(path.suffix + ".tmp")
                tmp.write_text(content)
                tmp.replace(path)
            print(outputs["comparison.md"], end="", flush=True)
            seen = signature
        if not args.watch or all(len(results.get(stage, {}).get("pairs", [])) == 4 for stage in MILESTONES):
            break
        for progress in args.root.glob("*_seed*/mlp/progress.json"):
            record = json.loads(progress.read_text())
            if record.get("state") in {"complete_with_failures", "wall_clock_complete"}:
                raise SystemExit(f"Evaluation incomplete, see {progress}")
        time.sleep(30)
    if args.diagnose:
        if len(results.get("100M", {}).get("pairs", [])) != 4:
            parser.error("The held-out diagnostic needs all four final evaluations")
        diagnostic = Path(__file__).with_name("evaluate_transition_contrast.py")
        subprocess.run([sys.executable, str(diagnostic), "--study", str(args.root.resolve()), "--out",
                        str(args.root.resolve() / "heldout_transition_diagnostic.json")], check=True,
                       env={**os.environ, "JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": ""})


if __name__ == "__main__":
    main()
