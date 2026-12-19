"""Pair the three mechanics-guidance PPO arms by frozen world and checkpoint."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.compare_early_action_effects import paired_difference, read_panel, summarize


MODES = {"control": "none", "correct": "correct", "shuffled": "shuffled"}
TOOLS = {"make_iron_pickaxe": "first_iron_pickaxe_step", "collect_diamond": "first_diamond_step"}


def milestones(directory, selected):
    """Use training step order and omit auxiliary directories outside the study."""
    if selected:
        return selected
    ordered = []
    for summary in directory.glob("evaluation_*/summary.json"):
        label = summary.parent.name.removeprefix("evaluation_")
        if label == "wallclock" or (label.endswith("m") and label[:-1].isdigit()):
            ordered.append((json.loads(summary.read_text())["training_steps"], label))
    return [label for _, label in sorted(ordered)]


def read_acquisitions(directory, mode):
    meta = json.loads((directory / "summary.json").read_text())
    if meta.get("mechanics_guidance", "none") != mode:
        raise ValueError(f"Guidance mode mismatch in {directory}")
    with (directory / "episodes.csv").open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["episode"]))
    data = {}
    for flag, timing_column in TOOLS.items():
        completed = np.array([int(row[flag]) for row in rows], dtype=bool)
        data[flag] = {"acquired": completed, "timing": None}
        if timing_column in rows[0]:
            steps = np.array([int(row[timing_column]) if row[timing_column] else 0 for row in rows])
            lengths = np.array([int(row["length"]) for row in rows])
            if not np.array_equal(completed, steps > 0) or np.any(steps > lengths):
                raise ValueError(f"Achievement flag and {timing_column} disagree in {directory}")
            data[flag]["timing"] = steps
    return data


def training_provenance(arms, labels):
    """Require matched training settings and each arm's own frozen checkpoint."""
    reference = None
    provenance = {}
    for arm, path in arms.items():
        spec = json.loads((path.parent / "experiment_config.json").read_text())
        infer = json.loads((path / "inference_config.json").read_text())
        manifest = json.loads((path / "run_manifest.json").read_text())
        prepared = json.loads((path.parent / "prepared.json").read_text())
        expected_mode = MODES[arm]
        if (spec["ppo"].pop("mechanics_guidance") != expected_mode
                or infer.pop("MECHANICS_GUIDANCE") != expected_mode
                or manifest["mechanics_guidance"] != expected_mode):
            raise ValueError(f"{path}: training and inference guidance modes disagree")
        if spec["resume_from"] or spec["resume_after"] or not manifest["fresh_training"]:
            raise ValueError(f"{path}: comparison expects training from scratch")
        spec.pop("name")
        spec["architectures"] = [cfg["name"] for cfg in spec["architectures"]]
        if (prepared["sources"] != manifest["source_sha256"]
                or prepared["config_sha256"] != manifest["config_sha256"]):
            raise ValueError(f"{path}: prepared and launched sources or config differ")
        common = (spec, infer, manifest["source_sha256"], manifest["trainable_parameters"])
        if reference is None:
            reference = common
        elif common != reference:
            raise ValueError(f"{path}: training settings, inference settings, parameters or source hashes differ")
        source_digests = manifest["source_sha256"]
        for name in ("evaluate_reward_shaped_ppo.py", "ppo_rnn_og.py",
                     "models/ppo_mechanics_guidance.py", "models/ppo_mechanics_rules.json"):
            snapshot = path.parent / "source_snapshot" / name
            if hashlib.sha256(snapshot.read_bytes()).hexdigest() != source_digests[name]:
                raise ValueError(f"{snapshot}: snapshot and manifest hashes differ")
        checkpoint_root = (Path(manifest["local_run"]) / "files/policies").resolve()
        for label in labels:
            evaluation = json.loads((path / f"evaluation_{label}/summary.json").read_text())
            ck = Path(evaluation["checkpoint"]).resolve()
            if ck.parent != checkpoint_root or ck.name != str(evaluation["training_steps"]) or not ck.is_dir():
                raise ValueError(f"{path}/evaluation_{label}: checkpoint does not belong to this training run")
        provenance[arm] = {"seed": spec["seed"], "guidance": expected_mode,
                           "trainable_parameters": manifest["trainable_parameters"],
                           "train_gpu": manifest["train_gpu"], "checkpoint_root": str(checkpoint_root),
                           "config_sha256": manifest["config_sha256"]}
    return provenance


def control_reproduction(current, archived):
    panels = [read_panel(path, "control") for path in (current, archived)]
    (new_summary, names, worlds, new), (old_summary, old_names, old_worlds, old) = panels
    protocol = ("training_steps", "training_seed", "evaluation_seed", "evaluation_batch",
                "max_episode_steps", "reset", "temperature", "world_seeds_file")
    if (names != old_names or worlds != old_worlds
            or any(new_summary[k] != old_summary[k] for k in protocol)):
        raise ValueError("Archived control has a different evaluation protocol")
    observations = []
    for directory in (current, archived):
        with (directory / "episodes.csv").open(newline="") as stream:
            observations.append(sorted(csv.DictReader(stream), key=lambda row: int(row["episode"])))
    shared = set(observations[0][0]) & set(observations[1][0])
    identical = sum(all(a[k] == b[k] for k in shared) for a, b in zip(*observations, strict=True))
    i = names.index("collect_diamond")
    diamond_new, diamond_old = new[:, i].astype(bool), old[:, i].astype(bool)
    return {"source": str(archived.resolve()), "worlds": len(worlds), "shared_csv_fields": sorted(shared),
            "identical_on_all_shared_fields": identical, "worlds_with_identical_22_flags": int((new == old).all(1).sum()),
            "current_diamonds": int(diamond_new.sum()), "archived_diamonds": int(diamond_old.sum()),
            "current_gains": int((diamond_new & ~diamond_old).sum()), "current_losses": int((~diamond_new & diamond_old).sum()),
            "current_mean_achievements": float(new.sum(axis=1).mean()), "archived_mean_achievements": float(old.sum(axis=1).mean())}


def compare(arms, selected, output):
    for path in arms.values():
        if not path.is_dir():
            raise ValueError(f"Missing arm directory {path}")
    labels = milestones(arms["control"], selected)
    if not labels:
        raise ValueError("No requested evaluations are complete")
    provenance = training_provenance(arms, labels)
    panels = {label: {arm: read_acquisitions(path / f"evaluation_{label}", MODES[arm])
                      for arm, path in arms.items()} for label in labels}
    # Reuse the main experiment's protocol checks, per-world pairing, 25M–100M
    # normalized achievement AUC, endpoint all-22 turnover, and bootstrap CIs.
    overall = summarize(arms, output, {arm: "control" for arm in arms}, labels)
    comparisons = [("control", "correct"), ("shuffled", "correct"), ("control", "shuffled")]
    rng = np.random.default_rng(439013)
    report = {"arm_modes": MODES, "protocol": overall["protocol"], "training_provenance": provenance,
              "primary_metric": "Diamond acquisition in the final 1,024-world evaluation at 100,007,936 environment steps",
              "primary_contrast": "correct_minus_control; correct_minus_shuffled assesses specificity",
              "timing_definition": "Steps count from the start of each episode. Early acquisition rates include all worlds, including episodes ending early. Median time conditions on success.",
              "checkpoints": {}}
    for label, panel in panels.items():
        per_arm, differences = {}, {}
        for arm, measures in panel.items():
            per_arm[arm] = {}
            for flag, values in measures.items():
                successful = values["acquired"]
                record = {"successes": int(successful.sum()), "worlds": len(successful),
                          "success_pct": 100 * float(successful.mean())}
                timing = values["timing"]
                if timing is not None:
                    record["median_steps_on_success"] = float(np.median(timing[successful])) if successful.any() else None
                    record["by_step_pct_all_worlds"] = {
                        t: 100 * float(np.mean(successful & (timing <= t))) for t in (250, 500, 1000, 2000)}
                per_arm[arm][flag] = record
        for first, second in comparisons:
            difference = {}
            for flag in TOOLS:
                a = panel[first][flag]["acquired"]
                b = panel[second][flag]["acquired"]
                delta = paired_difference(100 * b, 100 * a, rng)
                delta.update(gains=int((b & ~a).sum()), losses=int((~b & a).sum()))
                difference[flag] = delta
            differences[f"{second}_minus_{first}"] = difference
        report["checkpoints"][label] = {"arms": per_arm, "paired_difference_pp": differences}
    if "wallclock" in labels:
        final = [row for row in overall["curve"] if row["milestone"] == "wallclock"]
        if not all(row["worlds"] == 1024 and row["training_steps"] == 100007936 for row in final):
            raise ValueError("Final panel differs from the pre-specified number of worlds or training steps")
        endpoint = report["checkpoints"]["wallclock"]
        overall["primary_endpoint"] = {
            "successes_per_arm": {a: endpoint["arms"][a]["collect_diamond"]["successes"] for a in arms},
            "paired_differences_pp": {k: v["collect_diamond"] for k, v in endpoint["paired_difference_pp"].items()}}
        archive = (Path(__file__).resolve().parents[1] / "concept_mapping/runs/early_action_effects_100m"
                   / "seed50/control/gru/evaluation_wallclock")
        if archive.is_dir():
            overall["control_reproduction"] = control_reproduction(arms["control"] / "evaluation_wallclock", archive)
    overall["primary_metric"] = report["primary_metric"]
    overall["mechanics_guidance_modes"] = MODES
    (output / "comparison.json").write_text(json.dumps(overall, indent=2) + "\n")
    (output / "resource_acquisitions.json").write_text(json.dumps(report, indent=2) + "\n")
    return overall, report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True,
                        help="Parent of control/gru, correct/gru and shuffled/gru")
    parser.add_argument("--milestones", nargs="+", help="Checkpoint labels in increasing order")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    arms = {name: args.study / name / "gru" for name in MODES}
    output = args.out or args.study / "comparison"
    result, _ = compare(arms, args.milestones, output)
    print(json.dumps(result.get("primary_endpoint") or result["normalized_auc"] or result["differences"], indent=2))
