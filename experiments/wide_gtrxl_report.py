"""Report width-512 Craftax PPO outcomes on the existing paired evaluation worlds."""
import argparse
from pathlib import Path

import numpy as np

from experiments.gtrxl_report import interval, paired, read, read_panel
from experiments.trajectory_concepts_report import atomic


ROOT = Path(__file__).resolve().parents[1]
LABELS = {"wide": "GTrXL · 512", "gtrxl": "GTrXL · 96", "sru": "Continued SRU",
          "fresh_sru": "Fresh SRU"}
STAGES = {"initial": "Before imitation", "0": "After imitation", "10000000": "10M",
          "100000000": "100M", "erased_100000000": "100M erased"}
FINAL = "100000000"
ERASED = "erased_100000000"


def frozen_panel(folder, stage, online):
    worlds, metrics, meta = read_panel(folder)
    target = 0 if stage == "initial" else int(stage.removeprefix("erased_"))
    batch = online["num_envs"] * online["num_steps"]
    actual = ((target + batch - 1) // batch) * batch
    if meta["target_steps"] != target or meta["training_steps"] != actual:
        raise ValueError("Checkpoint interaction count differs from the scheduled update")
    if (len(worlds) != online["eval_worlds"] or meta["eval_seed"] != online["eval_seed"]
            or meta["eval_max_steps"] != online["eval_max_steps"]):
        raise ValueError("Evaluation world count, random seed or episode limit differs")
    return worlds, metrics, meta


def difference_row(label, seeds, left, right, issues):
    cells, deltas, ids = [], [], []
    for seed in seeds:
        if left.get(seed) is None or right.get(seed) is None:
            cells.append("—")
            continue
        try:
            delta = paired(left[seed], right[seed])
        except (ValueError, KeyError) as exc:
            issues.append(f"{label}, seed {seed} — {exc}")
            cells.append("—")
            continue
        ids.append(left[seed][0])
        deltas.append(delta)
        cells.append(interval(delta))
    mean = "—"
    if len(deltas) == len(seeds):
        if all(worlds == ids[0] for worlds in ids):
            mean = interval(np.mean(deltas, axis=0))
        else:
            issues.append(f"{label} — world sets differ across training seeds")
    return "| " + " | ".join([label, *cells, mean]) + " |"


def report(study_path, reference_path=None):
    study = Path(study_path)
    config = read(study / "preset.json")
    online, seeds = config["online"], config["seeds"]
    reference = Path(reference_path) if reference_path is not None else ROOT / config["comparison_study"]
    status_path = study / "status.json"
    status = read(status_path) if status_path.is_file() else {}
    lines = ["# Wider GTrXL in Craftax Classic", "",
             f"Each seed starts from the same trail SRU and receives {online['distill_steps']:,} "
             f"imitation steps followed by {online['max_steps']:,} PPO steps. The policies keep the "
             "20.5B-step observation encoder and decision heads frozen. The two GTrXL widths have "
             "one layer, four attention heads and a 64-step history.", "",
             "The width-512 runs use two V100s per seed. The earlier width-96 and SRU runs used "
             "one V100 per seed. The global batch and update counts match. Device count changes "
             "the training random streams and the examples used to normalize advantages on each "
             "device, so the width comparison includes those training differences.", "",
             "## Wide runs", "",
             "| Seed | GPUs | Stage | Imitation steps | PPO steps | Recent logged steps/s |",
             "| ---: | --- | --- | ---: | ---: | ---: |"]
    issues = []
    for seed in seeds:
        job_name = f"gtrxl_{seed}"
        job = status.get("jobs", {}).get(job_name, {})
        path = study / job_name / "progress.json"
        progress = read(path) if path.is_file() else {}
        state = job.get("state", "pending")
        stage = progress.get("stage", state) if state in {"running", "pending"} else state
        rate = progress.get("sps")
        speed = f"{rate:,.0f}" if rate is not None else "—"
        devices = ", ".join(str(n) for n in job.get("devices", [])) or "—"
        lines.append(f"| {seed} | {devices} | {stage} | {progress.get('distill_steps', 0):,} | "
                     f"{progress.get('steps', 0):,} | {speed} |")
        if job.get("error"):
            issues.append(f"Seed {seed} — {job['error']}")

    lines.extend(["", "## All 22 achievements", "",
                  f"Each entry counts wins on {online['eval_worlds']:,} full episodes on the same "
                  "worlds. An erased evaluation clears the learned memory every decision and "
                  "keeps the footprint trail available. Dashes mark pending or unavailable records.", "",
                  "| Policy | Training seed | " + " | ".join(STAGES.values()) + " |",
                  "| --- | ---: | " + " | ".join(["---:"] * len(STAGES)) + " |"])
    panels = {}
    for arm, label in LABELS.items():
        base, prefix = (study, "gtrxl") if arm == "wide" else (reference, arm)
        for seed in seeds:
            row = [label, str(seed)]
            for stage in STAGES:
                directory = base / f"{prefix}_{seed}" / "evaluation" / stage
                cell = "—"
                if (directory / "summary.json").is_file():
                    try:
                        panel = frozen_panel(directory, stage, online)
                        panels.setdefault((arm, stage), {})[seed] = panel
                        wins = panel[2]["all_22"]
                        cell = f"{wins} ({wins/len(panel[0]):.1%})"
                    except (ValueError, KeyError, OSError) as exc:
                        issues.append(f"{label}, seed {seed}, {STAGES[stage]} — {exc}")
                row.append(cell)
            lines.append("| " + " | ".join(row) + " |")

    lines.extend(["", "## Paired win-rate changes", "",
                  "Each entry gives the difference in percentage points and its 95% bootstrap "
                  "interval over paired worlds. The mean averages the training seeds within a "
                  "world before resampling and describes these two seeds.", "",
                  "| Comparison | " + " | ".join(f"Seed {seed}" for seed in seeds) + " | Mean |",
                  "| --- | " + " | ".join(["---:"] * (len(seeds) + 1)) + " |"])
    for stage in ("0", "10000000", FINAL):
        for arm in ("gtrxl", "sru", "fresh_sru"):
            label = f"{STAGES[stage]} · width 512 minus {LABELS[arm]}"
            lines.append(difference_row(label, seeds, panels.get(("wide", stage), {}),
                                        panels.get((arm, stage), {}), issues))
    for arm in LABELS:
        label = f"100M · {LABELS[arm]}, intact minus erased"
        lines.append(difference_row(label, seeds, panels.get((arm, FINAL), {}),
                                    panels.get((arm, ERASED), {}), issues))
    if issues:
        lines.extend(["", "## Records requiring review", "", *[f"- {issue}" for issue in issues]])
    atomic(study / "RESULTS.md", "\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    report(parser.parse_args().study)
