"""Summarize the paired Craftax memory replacement study."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.trajectory_concepts_report import atomic


LABELS = {"gtrxl": "GTrXL", "sru": "Continued SRU", "fresh_sru": "Fresh SRU"}
METRICS = ("all_22", "collect_diamond", "eat_plant")


def read(path):
    return json.loads(path.read_text())


def read_panel(folder):
    meta = read(folder / "summary.json")
    with (folder / "episodes.csv").open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["world_seed"]))
    worlds = tuple(int(row["world_seed"]) for row in rows)
    if not worlds or len(worlds) != len(set(worlds)) or len(worlds) != meta["worlds"]:
        raise ValueError("Evaluation has missing or duplicate worlds")
    metrics = np.asarray([[int(row[name]) for name in METRICS] for row in rows], dtype=int)
    if not np.isin(metrics, (0, 1)).all() or metrics[:, 0].sum() != meta["all_22"]:
        raise ValueError("Episode outcomes disagree with the evaluation summary")
    if any(int(row["terminal"]) != 1 for row in rows) or not meta["regular_reset"]:
        raise ValueError("The panel requires complete episodes with regular resets")
    return worlds, metrics, meta


def paired(panel_a, panel_b):
    worlds, metrics, meta = panel_a
    control_worlds, control, comparator = panel_b
    if worlds != control_worlds:
        raise ValueError("World sets differ")
    for field in ("eval_seed", "eval_max_steps", "training_steps"):
        if meta[field] != comparator[field]:
            raise ValueError(f"Policies have different {field}")
    return metrics[:, 0] - control[:, 0]


def interval(delta):
    # Resampling counts of unique differences is equivalent to resampling paired worlds.
    values, frequencies = np.unique(delta, return_counts=True)
    generator = np.random.default_rng(477281)
    resamples = generator.multinomial(len(delta), frequencies / len(delta), size=10000)
    draws = 100.0 * (resamples @ values) / len(delta)
    lo, hi = np.quantile(draws, (0.025, 0.975))
    return f"{100 * delta.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]"


def stage_name(key):
    if key == "initial":
        return "Before distillation"
    if key.startswith("erased_"):
        return f"{int(key.removeprefix('erased_')):,} · erased"
    return f"{int(key):,}"


def report(study_path):
    study = Path(study_path)
    preset = read(study / "preset.json")
    online, arms, seeds = preset["online"], preset["arms"], preset["seeds"]
    target = int(online["max_steps"])
    status_path = study / "status.json"
    jobs = read(status_path).get("jobs", {}) if status_path.exists() else {}
    lines = [
        "# Craftax memory replacement",
        "",
        f"Each policy targets {target:,} additional PPO environment steps. All arms share the trail "
        "policy’s symbolic observations, previous action, displacement, and fading footprints. "
        "The fresh SRU and GTrXL learn a new memory. The continued SRU retains its pretrained memory.",
        "",
        "## Training progress", "",
        "| Policy | Seed | Stage | PPO steps | Distillation steps | PPO steps/s |",
        "| --- | ---: | --- | ---: | ---: | ---: |",
    ]
    panels, issues = {}, []
    for arm in arms:
        for seed in seeds:
            job = f"{arm}_{seed}"
            folder = study / job
            path = folder / "progress.json"
            progress = read(path) if path.exists() else {}
            stage = progress.get("stage") or jobs.get(job, {}).get("state", "pending")
            rate = progress.get("sps")
            speed = "—" if rate is None else f"{rate:,.0f}"
            lines.append(f"| {LABELS[arm]} | {seed} | {stage} | {progress.get('steps', 0):,} | "
                         f"{progress.get('distill_steps', 0):,} | {speed} |")
            for summary in sorted((folder / "evaluation").glob("*/summary.json")):
                key = summary.parent.name
                if key != "initial" and not key.removeprefix("erased_").isdigit():
                    continue
                try:
                    panels[key, arm, seed] = read_panel(summary.parent)
                except (ValueError, KeyError, OSError) as exc:
                    issues.append(f"{job}, {key} — {exc}.")

    lines += ["", "## Frozen policies", "",
              "Each cell counts wins on the evaluation worlds. All 22 requires every achievement in one episode. "
              "Erased evaluations clear the learned memory before each decision and retain the footprint trail.", "",
              "| PPO step target | Actual PPO steps | Policy | Seed | Worlds | All 22 | Diamond | Ate plant |",
              "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    steps = sorted({int(key) for key, _, _ in panels if key.isdigit()})
    erased = sorted({key for key, _, _ in panels if key.startswith("erased_")},
                    key=lambda key: int(key.removeprefix("erased_")))
    for key in ["initial", *map(str, steps), *erased]:
        for arm in arms:
            for seed in seeds:
                if (key, arm, seed) not in panels:
                    continue
                worlds, metrics, meta = panels[key, arm, seed]
                wins, diamond, plant = metrics.sum(axis=0)
                lines.append(f"| {stage_name(key)} | {meta['training_steps']:,} | {LABELS[arm]} | {seed} | "
                             f"{len(worlds):,} | {wins:,} ({wins/len(worlds):.2%}) | {diamond:,} | {plant:,} |")
    if not panels:
        lines.extend(["", "The first completed evaluation is pending."])

    lines.extend(["", "## Paired all-22 differences", "",
                  "Differences are in percentage points. Each 95% bootstrap interval resamples paired worlds. "
                  "The two-seed mean first averages within each world and describes those training seeds. "
                  "The comparisons at earlier checkpoints are exploratory.", "",
                  "| PPO step target | First policy minus second | Training seed | Worlds | Difference [95% interval] |",
                  "| ---: | --- | ---: | ---: | ---: |"])
    comparisons = [(str(step), "gtrxl", str(step), comparator) for step in steps for comparator in ("sru", "fresh_sru")]
    comparisons.extend((key, arm, key.removeprefix("erased_"), arm) for key in erased for arm in arms)
    count = 0
    for key_a, arm_a, key_b, arm_b in comparisons:
        deltas = []
        text = f"{LABELS[arm_a]} erased − intact" if key_a in erased else f"{LABELS[arm_a]} − {LABELS[arm_b]}"
        for seed in seeds:
            a, b = panels.get((key_a, arm_a, seed)), panels.get((key_b, arm_b, seed))
            if a is None or b is None:
                continue
            try:
                delta = paired(a, b)
            except (ValueError, KeyError) as exc:
                issues.append(f"{text} at {key_b} steps, seed {seed} — {exc}.")
                continue
            count += 1
            deltas.append((a[0], delta))
            lines.append(f"| {stage_name(key_b)} | {text} | {seed} | {len(delta):,} | {interval(delta)} |")
        if len(deltas) == len(seeds) and len(seeds) > 1:
            if all(worlds == deltas[0][0] for worlds, _ in deltas):
                average = np.mean([delta for _, delta in deltas], axis=0)
                lines.append(f"| {stage_name(key_b)} | {text} | Mean | {len(average):,} | {interval(average)} |")
            else:
                issues.append(f"{text} at {key_b} steps has different worlds across training seeds.")
    if not count:
        lines.extend(["", "The first matched evaluation is pending."])
    if issues:
        lines.extend(["", "## Evaluation records requiring review", "", *[f"- {issue}" for issue in issues]])
    atomic(study / "RESULTS.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    report(parser.parse_args().study)
