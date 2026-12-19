"""Cross training-time and evaluation-time mechanics guidance at the final checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.compare_early_action_effects import paired_difference, read_panel
from run_policy_randomness_sweep import reserve_gpu
from run_reward_shaped_architectures import checkpoint_ready, environment


FINAL_STEP = 100007936
TRAINED = {"control": "none", "correct": "correct"}
CROSSED = {"control": "correct", "correct": "none"}


def load(path):
    return json.loads(path.read_text())


def name(arm, mode):
    return f"{arm}_as_{mode}"


def checkpoint_for(architecture):
    run = load(architecture / "run_manifest.json")
    return (Path(run["local_run"]) / "files/policies" / str(FINAL_STEP)).resolve()


def run_panel(study, arm, gpu):
    architecture = study / arm / "gru"
    mode = CROSSED[arm]
    cross = study / "crossover"
    cross.mkdir(exist_ok=True)
    record = load(architecture / "inference_config.json")
    if record.get("MECHANICS_GUIDANCE", "none") != TRAINED[arm]:
        raise ValueError(f"Unexpected guidance in {architecture}")
    final_ck = checkpoint_for(architecture)
    if not checkpoint_ready(final_ck):
        raise ValueError(f"Final checkpoint has not completed at {final_ck}")
    hashes = load(architecture / "run_manifest.json")["source_sha256"]
    for source in ("evaluate_reward_shaped_ppo.py", "ppo_rnn_og.py",
                   "models/ppo_mechanics_guidance.py", "models/ppo_mechanics_rules.json"):
        if hashlib.sha256((ROOT / source).read_bytes()).hexdigest() != hashes[source]:
            raise ValueError(f"{source} differs from the primary evaluation sources")

    destination = cross / name(arm, mode)
    if destination.exists():
        report = load(destination / "summary.json")
        if (Path(report["checkpoint"]).resolve() != final_ck
                or report.get("mechanics_guidance") != mode or report["episodes"] != 1024):
            raise ValueError(f"Unexpected existing results in {destination}")
        return
    record["MECHANICS_GUIDANCE"] = mode
    config_file = cross / f"{name(arm, mode)}.json"
    config_file.write_text(json.dumps(record, indent=2) + "\n")

    with reserve_gpu(gpu, time.time() + 180), TemporaryDirectory(prefix=".running-", dir=cross) as temporary:
        out = Path(temporary) / "evaluation"
        cmd = [sys.executable, "-u", str(ROOT / "evaluate_reward_shaped_ppo.py"),
               "--config-json", str(config_file), "--checkpoint", str(final_ck), "--out", str(out),
               "--episodes", "1024", "--batch", "128", "--seed", "29112689", "--temperature", "1.0"]
        with (cross / f"{name(arm, mode)}.log").open("a") as log:
            subprocess.run(cmd, cwd=ROOT, env=environment(gpu), stdout=log, stderr=subprocess.STDOUT, check=True)
        out.rename(destination)


def score(study):
    cross = study / "crossover"
    protocol = None
    panels = {}
    records = {}
    for arm, trained_mode in TRAINED.items():
        architecture = study / arm / "gru"
        checkpoint = checkpoint_for(architecture)
        for mode in ("none", "correct"):
            cell = name(arm, mode)
            path = architecture / "evaluation_wallclock" if mode == trained_mode else cross / cell
            summary, achievements, ids, flags = read_panel(path, "control")
            if (Path(summary["checkpoint"]).resolve() != checkpoint or summary["training_steps"] != FINAL_STEP
                    or summary["episodes"] != 1024 or summary.get("mechanics_guidance", "none") != mode
                    or summary["training_seed"] != 50 or summary["evaluation_seed"] != 29112689):
                raise ValueError(f"Wrong checkpoint or panel provenance for {cell}")
            identity = (ids, achievements, *(summary[k] for k in (
                "evaluation_batch", "max_episode_steps", "reset", "maps", "temperature", "world_seeds_file")))
            if protocol is None:
                protocol = identity
            elif protocol != identity:
                raise ValueError("Different worlds or evaluation conditions in crossed panels")
            iron = flags[:, achievements.index("make_iron_pickaxe")].astype(bool)
            diamond = flags[:, achievements.index("collect_diamond")].astype(bool)
            if np.any(diamond & ~iron):
                raise ValueError(f"Diamond without an iron pickaxe achievement in {cell}")
            all22 = flags.all(axis=1)
            counts = flags.sum(axis=1)
            panels[cell] = {"diamond_pp": 100 * diamond, "iron_pickaxe_pp": 100 * iron,
                            "all_22_pp": 100 * all22, "mean_achievements": counts}
            records[cell] = dict(training=arm, evaluation=mode, checkpoint=str(checkpoint),
                                 source=str(path.resolve()), worlds=len(ids), diamond_wins=int(diamond.sum()),
                                 iron_pickaxe_wins=int(iron.sum()), all_22_wins=int(all22.sum()),
                                 mean_achievements=float(counts.mean()))
    contrasts = {}
    rng = np.random.default_rng(869013)
    pairs = {
        "train_with_guidance_at_eval_none": ("correct_as_none", "control_as_none"),
        "train_with_guidance_at_eval_correct": ("correct_as_correct", "control_as_correct"),
        "add_hint_to_control_weights": ("control_as_correct", "control_as_none"),
        "add_hint_to_guidance_trained_weights": ("correct_as_correct", "correct_as_none"),
    }
    for label, (high, low) in pairs.items():
        contrasts[label] = {metric: paired_difference(panels[high][metric], panels[low][metric], rng)
                            for metric in panels[high]}
    interaction = {}
    for metric in panels["correct_as_correct"]:
        gain_correct = panels["correct_as_correct"][metric] - panels["correct_as_none"][metric]
        gain_control = panels["control_as_correct"][metric] - panels["control_as_none"][metric]
        interaction[metric] = paired_difference(gain_correct, gain_control, rng)
    results = {"cells": records, "paired_contrasts": contrasts, "training_by_hint_interaction": interaction,
               "uncertainty": "5,000 percentile bootstrap draws over paired worlds, conditional on these frozen weights"}
    (cross / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--run", choices=TRAINED, help="Training arm whose crossed evaluation to run")
    action.add_argument("--score", action="store_true", help="Summarize the four completed panels")
    parser.add_argument("--gpu", type=int)
    args = parser.parse_args()
    if args.run and args.gpu is None:
        parser.error("--run requires --gpu")
    if args.run:
        run_panel(args.study.resolve(), args.run, args.gpu)
    else:
        print(json.dumps(score(args.study.resolve())["cells"], indent=2))
