"""Measure retained follower genes against the founding population on new worlds."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


METRICS = ("all_22", "n_achievements", "collect_diamond", "eat_plant")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def candidates(learner, steps, learned=None):
    founders = np.asarray(json.loads((learner / "founder.json").read_text())["codes"], dtype=np.float32)
    if founders.ndim != 2 or (learned is None and not np.all(founders[0] == 0)) or not np.isfinite(founders).all():
        raise ValueError("Invalid founding population")
    # The held-out worlds never enter this selection. A resumed or longer study
    # can contain later generations, so require a generation available at this checkpoint.
    for path in sorted(learner.glob("generation_*.json"), reverse=True):
        g = json.loads(path.read_text())
        if g["steps"] <= steps:
            break
    else:
        raise ValueError("No completed selection at or before this checkpoint")
    bank = np.asarray(g["bank"], dtype=np.float32)
    elites = g["elites"]
    if (bank.shape != founders.shape or not np.isfinite(bank).all() or not elites
            or len(set(elites)) != len(elites) or any(i <= 0 or i >= len(bank) for i in elites)):
        raise ValueError("Invalid trained population or elite slots")
    genes = {"master": founders[0]}
    if learned is not None:
        # Evaluate the same slots at initialization and at the frozen checkpoint.
        return {"master": learned[0], **{f"founder_{i}": founders[i] for i in elites},
                **{f"elite_{i}": learned[i] for i in elites}}, path
    genes.update({f"founder_{i}": founders[i] for i in range(1, len(founders))})
    genes.update({f"elite_{i}": bank[i] for i in elites})
    return genes, path


def summarize(outcomes, seed):
    by_group = {"master": ["master"], "elite": [k for k in outcomes if k.startswith("elite_")],
                "founder": [k for k in outcomes if k.startswith("founder_")]}
    groups = {name: {metric: np.mean([outcomes[k][metric] for k in keys], axis=0) for metric in METRICS}
              for name, keys in by_group.items()}
    size = len(groups["master"]["all_22"])
    draws = np.random.default_rng(seed).integers(size, size=(4000, size))
    diffs = {}
    for metric in METRICS:
        paired = groups["elite"][metric] - groups["founder"][metric]
        lo, hi = np.quantile(paired[draws].mean(axis=1), [.025, .975])
        diffs[metric] = {"difference": float(paired.mean()), "paired_world_ci95": [float(lo), float(hi)]}
    return {
        "means": {name: {m: float(a.mean()) for m, a in values.items()} for name, values in groups.items()},
        "elite_minus_founder": diffs,
        "units": "Achievement count in [0,22]. Binary outcomes are proportions in [0,1].",
        "interpretation": "One frozen EPO network. Elites selected on training only; average all elite codes "
                          "versus average all nonmaster founder codes on the same held-out worlds. "
                          "Intervals resample worlds and condition on this training run and these codes. "
                          "This measures code performance at the final weights, including co-adaptation. "
                          "The primary arm comparison deploys only the zero-context master.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["config", "learner", "checkpoint", "out"]:
        parser.add_argument(f"--{arg}", type=Path, required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, default=41729063)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    if min(args.worlds, args.batch, args.steps) <= 0:
        parser.error("Steps, worlds and batch must be positive")
    from evaluate_fresh_epo import evaluation_policy, load_checkpoint, make_rollout, world_panel
    preset = json.loads(args.config.read_text())
    params, _ = load_checkpoint(args.checkpoint, "evo", args.steps)
    genes, generation_file = candidates(args.learner, args.steps, params.get("embeddings"))
    panel = np.asarray(world_panel(args.seed, args.worlds), dtype=np.uint32)
    env, model = evaluation_policy(preset)
    rollout = make_rollout(env, model, args.seed, 10000)
    args.out.mkdir(exist_ok=True, parents=True)
    identity = {"checkpoint_steps": args.steps, "checkpoint_sha256": digest(args.checkpoint),
                "generation_file": generation_file.name, "generation_sha256": digest(generation_file),
                "preset_sha256": digest(args.config), "seed": args.seed, "worlds": panel.tolist(),
                "codes": {name: code.tolist() for name, code in genes.items()}}
    manifest = args.out / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError(f"Another audit already exists in {args.out}")
    write_json(manifest, identity)
    outcomes = {}
    for name, code in genes.items():
        path = args.out / f"{name}.json"
        if not path.exists():
            metrics = {m: [] for m in METRICS}
            for start in range(0, len(panel), args.batch):
                worlds = panel[start:start + args.batch]
                values = rollout(params, np.resize(worlds, args.batch), code)
                for m in metrics:
                    metrics[m].extend(np.asarray(values[m])[:len(worlds)].tolist())
            write_json(path, metrics)
        outcomes[name] = json.loads(path.read_text())
        if any(len(outcomes[name][m]) != len(panel) for m in METRICS):
            raise ValueError(f"Incomplete audit results in {path}")
        print(f"{name}: {sum(outcomes[name]['all_22'])}/{len(panel)} all-22 wins", flush=True)
    summary = summarize(outcomes, args.seed)
    if "embeddings" in params:
        summary["interpretation"] = ("One frozen EPO network. The leader uses its learned embedding. "
                                     "The two parent slots from the final generation are evaluated with "
                                     "their checkpoint embeddings and their own founding embeddings.")
    write_json(args.out / "summary.json", summary)


if __name__ == "__main__":
    main()
