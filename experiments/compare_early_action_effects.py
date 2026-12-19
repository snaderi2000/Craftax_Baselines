"""Compare scratch PPO, neural action effects, and symbolic rules on matched frozen worlds."""

import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np


PRIMARY_MILESTONES = ["25m", "50m", "75m", "wallclock"]


def read_panel(directory, arm):
    summary = json.loads((directory / "summary.json").read_text())
    if summary.get("action_effect_mode") != arm or summary.get("mask_action_effects"):
        raise ValueError(f"{directory}: expected an unmasked {arm} evaluation")
    achievements = sorted(summary["achievement_success_pct"])
    if len(achievements) != 22 or summary["trials_per_world"] != 1:
        raise ValueError(f"{directory}: expected all 22 achievements and one trial per world")
    with (directory / "episodes.csv").open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: int(row["episode"]))
    if len(rows) != summary["episodes"] or any(int(r["episode"]) != i for i, r in enumerate(rows)):
        raise ValueError(f"{directory}: incomplete or duplicate episode IDs")
    worlds = [(int(r["episode"]), r.get("world_seed")) for r in rows]
    flags = np.array([[int(row[key]) for key in achievements] for row in rows])
    if not np.isin(flags, [0, 1]).all():
        raise ValueError(f"{directory}: invalid achievement flags")
    wins = flags.all(axis=1)
    if not all((r["all_22"] == "True") == won for r, won in zip(rows, wins)):
        raise ValueError(f"{directory}: all-22 outcome disagrees with achievement flags")
    return summary, achievements, worlds, flags


def paired_difference(treatment, baseline, rng):
    """Resample differences on whole worlds, including each world's entire curve for AUC."""
    difference = treatment.astype(float) - baseline
    boot = np.empty(5000)
    for i in range(0, len(boot), 100):
        sample = rng.choice(difference, size=(100, len(difference)), replace=True)
        boot[i:i+100] = sample.mean(axis=1)
    return dict(difference=float(difference.mean()), ci95=np.quantile(boot, [.025, .975]).tolist())


def curve_auc(curves, steps, indices, pairs, rng):
    x = np.array(steps)[indices]
    widths = np.diff(x) / (x[-1] - x[0])
    values_by_arm = {}
    for arm, curve in curves.items():
        values = np.stack(curve)[indices]
        values_by_arm[arm] = widths @ ((values[1:] + values[:-1]) * .5)
    return dict(
        training_step_range=[int(x[0]), int(x[-1])], worlds=len(next(iter(values_by_arm.values()))),
        units="mean achievements per episode",
        arm_means={arm: float(values.mean()) for arm, values in values_by_arm.items()},
        differences={f"{treatment}_minus_{baseline}": paired_difference(
            values_by_arm[treatment], values_by_arm[baseline], rng) for baseline, treatment in pairs},
    )


def summarize(arms, out, modes=None, milestones=None):
    modes = modes or {name: name for name in arms}
    specifications = {}
    for label, directory in arms.items():
        mode, _, initializer = modes[label].partition(":")
        if mode not in ("control", "neural", "rules") or (
                initializer and (mode != "rules" or initializer not in ("random", "one_literal"))):
            raise ValueError(f"Unknown action-effect mode {modes[label]}")
        if label == "rules_one_literal" and (mode != "rules" or initializer not in ("", "one_literal")):
            raise ValueError("rules_one_literal requires the one_literal rules initializer")
        aux_only = label == "neural_aux_only"
        if aux_only and mode != "neural":
            raise ValueError("neural_aux_only requires the neural action-effect head")
        rule_init = (initializer or ("one_literal" if label == "rules_one_literal" else "random")) if mode == "rules" else None
        cfg_file = directory / "inference_config.json"
        if cfg_file.exists() or rule_init == "one_literal" or mode == "neural":
            cfg = {k.upper(): v for k, v in json.loads(cfg_file.read_text()).items()}
            if cfg.get("ACTION_EFFECT_MODE", "control") != mode:
                raise ValueError(f"{directory}: unexpected ACTION_EFFECT_MODE for {label}")
            if rule_init and cfg.get("EFFECT_RULE_INIT", "random") != rule_init:
                raise ValueError(f"{directory}: expected EFFECT_RULE_INIT={rule_init} for {label}")
            if mode == "neural" and cfg.get("EFFECT_AUX_ONLY", False) is not aux_only:
                raise ValueError(f"{directory}: expected EFFECT_AUX_ONLY={aux_only} for {label}")
        specifications[label] = dict(mode=mode, rule_init=rule_init, aux_only=aux_only)
    if milestones is None:
        milestones = PRIMARY_MILESTONES.copy()
        zero_exists = [(directory / "evaluation_0m" / "summary.json").is_file() for directory in arms.values()]
        if any(zero_exists) and not all(zero_exists):
            raise ValueError("Only some arms have a step-zero frozen evaluation")
        if all(zero_exists):
            milestones.insert(0, "0m")
    elif not milestones or len(set(milestones)) != len(milestones):
        raise ValueError("Select at least one milestone and supply every label only once")
    rng = np.random.default_rng(714638)
    extra_rng = np.random.default_rng(714639)
    report = dict(
        primary_metric="Trapezoidal time average of mean achievements at 25M, 50M, 75M and the 100M endpoint",
        uncertainty="Paired world-bootstrap percentile 95% intervals, conditional on one training seed",
        arms=specifications, milestones=milestones, curve=[], checkpoints={}, differences={}, normalized_auc=None,
    )
    panel_fields = ("training_seed", "evaluation_seed", "temperature", "max_episode_steps",
                    "evaluation_batch", "maps", "reset", "world_seeds_file")
    protocol = None
    common_worlds = None
    all_achievements = None
    curves = {arm: [] for arm in arms}
    actual_steps = []
    labels = list(arms)
    pairs = list(combinations(labels, 2))
    for milestone in milestones:
        matched_worlds = None
        step = None
        outcomes = {}
        for arm, path in arms.items():
            directory = path / f"evaluation_{milestone}"
            summary, achievements, worlds, flags = read_panel(directory, specifications[arm]["mode"])
            parameters = {key: summary[key] for key in panel_fields}
            if protocol is None:
                protocol = parameters
                all_achievements = achievements
                common_worlds = worlds[:256]
            if parameters != protocol or achievements != all_achievements:
                raise ValueError(f"{directory}: protocol or achievement list differs")
            if worlds[:len(common_worlds)] != common_worlds:
                raise ValueError(f"{directory}: learning-curve worlds differ")
            if matched_worlds is None:
                matched_worlds, step = worlds, summary["training_steps"]
            if worlds != matched_worlds or step != summary["training_steps"]:
                raise ValueError(f"{directory}: arms have different worlds or step counts")
            counts = flags.sum(axis=1)
            pct = flags.mean(axis=0) * 100
            wins = flags.all(axis=1)
            outcomes[arm] = counts, wins
            curves[arm].append(counts[:len(common_worlds)])
            row = dict(
                arm=arm, milestone=milestone, training_steps=step, worlds=len(counts),
                mean_achievements=float(counts.mean()), all_22_wins=int(wins.sum()),
                all_22_pct=float(100 * wins.mean()),
                crafter_score=float(np.expm1(np.log1p(pct).mean())),
                mean_original_return=summary["mean_original_return"],
                mean_achievements_on_curve_panel=float(curves[arm][-1].mean()),
            )
            report["curve"].append(row)
            report["checkpoints"].setdefault(arm, {})[milestone] = dict(
                checkpoint=summary["checkpoint"], source=str(directory.resolve()),
                achievement_pct=dict(zip(achievements, pct.tolist())),
            )
        if actual_steps and step <= actual_steps[-1]:
            raise ValueError("Actual checkpoint steps must increase")
        actual_steps.append(step)
        comparisons = report["differences"][milestone] = {}
        checkpoint_rng = rng if milestone in PRIMARY_MILESTONES else extra_rng
        for baseline, treatment in pairs:
            base_count, base_wins = outcomes[baseline]
            count, wins = outcomes[treatment]
            comparisons[f"{treatment}_minus_{baseline}"] = dict(
                mean_achievements=paired_difference(count, base_count, checkpoint_rng),
                all_22_pp=paired_difference(100 * wins, 100 * base_wins, checkpoint_rng),
                all_22_gains=int((wins & ~base_wins).sum()),
                all_22_losses=int((base_wins & ~wins).sum()),
            )

    if all(label in milestones for label in PRIMARY_MILESTONES):
        primary = [milestones.index(label) for label in PRIMARY_MILESTONES]
        report["normalized_auc"] = curve_auc(curves, actual_steps, primary, pairs, rng)
    if milestones != PRIMARY_MILESTONES and len(milestones) >= 2:
        report["selected_window_auc"] = curve_auc(curves, actual_steps, list(range(len(milestones))), pairs, extra_rng)
    if all(label in milestones for label in ["10m", "20m", "25m"]):
        early = [milestones.index(label) for label in ["10m", "20m", "25m"]]
        report["early_10m_25m_auc"] = curve_auc(curves, actual_steps, early, pairs, extra_rng)
    report["protocol"] = protocol
    out.mkdir(parents=True, exist_ok=True)
    with (out / "learning_curve.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report["curve"][0]))
        writer.writeheader()
        writer.writerows(report["curve"])
    (out / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arm in ("control", "neural", "rules"):
        parser.add_argument(f"--{arm}", type=Path, help=f"{arm} directory containing evaluation_*")
    parser.add_argument("--arm", nargs=3, action="append", metavar=("LABEL", "MODE", "PATH"), default=[],
                        help="Add a named control, neural, rules, rules:random or rules:one_literal arm.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--milestones", nargs="+", help="Evaluation labels in increasing step order. Default: 25m 50m 75m wallclock.")
    args = parser.parse_args()
    arms = {name: getattr(args, name) for name in ("control", "neural", "rules") if getattr(args, name)}
    modes = {name: name for name in arms}
    for label, mode, path in args.arm:
        if label in arms:
            parser.error(f"Duplicate label {label}")
        arms[label], modes[label] = Path(path), mode
    if len(arms) < 2:
        parser.error("Supply at least two arms to compare")
    if len({path.resolve() for path in arms.values()}) != len(arms):
        parser.error("Each arm must have a distinct run directory")
    report = summarize(arms, args.out, modes, args.milestones)
    primary = report["normalized_auc"]
    print(json.dumps(primary or report.get("selected_window_auc") or report["differences"], indent=2))


if __name__ == "__main__":
    main()
