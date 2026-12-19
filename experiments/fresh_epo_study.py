"""Supervise equal-step, fresh end-to-end EPO and PPO across two disjoint GPU groups."""
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time

from experiments.trajectory_concepts_study import utc
from run_reward_shaped_architectures import PYTHON, ROOT, write_json
from run_trail_epo_study import read, reserve, run

ARCHIVED_TRAINER = Path("concept_mapping/runs/wide_sru_20p2b_fading_trail/trainer")
SOURCES = [
    "train_fresh_epo.py", "train_trail_epo.py", "evaluate_fresh_epo.py",
    "experiments/fresh_epo_study.py", "experiments/fresh_epo_gene_audit.py",
    "run_ppo_study.py", "run_trail_epo_study.py",
    "cap_reward_shaped_runs.py", "run_reward_shaped_architectures.py",
    "experiments/trajectory_concepts_ppo.py", "experiments/trajectory_concepts_study.py",
    "experiments/gtrxl_ppo.py", "experiments/gtrxl_memory.py",
] + [str(ARCHIVED_TRAINER / name) for name in (
    "sparse_resets.py", "fused_sru.py", "symbolic_fading_trail.py", "symbolic_motion_inputs.py",
    "symbolic_map_memory.py", "wrappers.py", "ppo_rnn_og.py", "models/sru_gru.py",
)]
ARMS = ("epo", "ppo")


def align(step, batch):
    return math.ceil(step / batch) * batch


def prepare(cfg, out):
    arms, online, budget, evaluation = (cfg[k] for k in ("arms", "online", "budget", "evaluation"))
    if set(arms) != set(ARMS) or not arms["epo"] or len(arms["epo"]) != len(arms["ppo"]):
        raise ValueError("Expected equally sized nonempty EPO and PPO GPU groups")
    devices = arms["epo"] + arms["ppo"]
    if len(devices) != len(set(devices)) or any(type(g) is not int or g < 0 for g in devices):
        raise ValueError("GPU groups must be distinct nonnegative physical IDs")
    if online["num_envs"] % (len(arms["epo"]) * online["minibatches"]):
        raise ValueError("Incomplete local PPO minibatches")
    if not 0 < budget["evaluation_reserve_minutes"] < 60 * budget["max_hours"]:
        raise ValueError("Expected both training and evaluation time")
    if not 0 < budget["benchmark_fraction"] <= 1 or not 0 < budget["target_increment"] <= budget["ceiling"]:
        raise ValueError("Invalid budget calibration settings")
    if len({cfg["seed"], evaluation["development_seed"], evaluation["final_seed"]}) != 3:
        raise ValueError("Training, development and final evaluation seeds must be distinct")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "preset.json"
    if path.exists() and read(path) != cfg:
        raise ValueError(f"An existing study uses different settings: {out}")
    if not path.exists():
        write_json(path, cfg)


def fingerprint(cfg):
    paths = SOURCES + (["experiments/fresh_epo_extension_config.py"] if cfg.get("resume_study") else [])
    sources = {s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest() for s in paths}
    digest = hashlib.sha256(json.dumps([cfg, sources], sort_keys=True).encode()).hexdigest()
    return digest, sources


def calibrated(cfg, speeds):
    budget, online = cfg["budget"], cfg["online"]
    batch = online["num_steps"] * online["num_envs"]
    seconds = budget["max_hours"] * 3600 - 60 * budget["evaluation_reserve_minutes"]
    slow = min(speeds.values())
    if not all(math.isfinite(s) and s > 0 for s in speeds.values()):
        raise ValueError(f"Invalid benchmark rates: {speeds}")
    steplimit = min(slow * seconds * budget["benchmark_fraction"], budget["ceiling"])
    increment = budget["target_increment"]
    rounded = int(steplimit // increment) * increment or int(steplimit)
    total = max(batch, (rounded // batch) * batch)
    milestones = {align(n, batch) for n in range(increment, total, increment)}
    milestones.update((align(100_000_000, batch), align(cfg["evaluation"]["early_checkpoint"], batch), total))
    realized = dict(cfg, online={**online, "max_steps": total,
                                  "checkpoints": sorted(n for n in milestones if 0 < n <= total)})
    return realized


def paired_train(config, root, devices, handles, *, smoke=False, stop_at=None, deadline=None):
    def one(arm):
        out = root / arm
        args = ["train_fresh_epo.py", "--config", config, "--out", out, "--arm", arm, "--require-gpu"]
        if smoke:
            args.append("--smoke")
        if stop_at is not None:
            args.extend(["--stop-at", stop_at])
        # Re-entering a completed stage is idempotent, including after a detached worker restart.
        latest = out / "latest.json"
        if latest.exists() and stop_at is not None and read(latest)["steps"] >= stop_at:
            return
        if deadline is not None:
            args.extend(["--deadline", deadline])
        gpus = devices[arm]
        fds = [handles[g] for g in gpus]
        for attempt in range(2):
            try:
                run(args, out / "training.log", gpus, fds, None if deadline is None else deadline + 120)
                break
            except RuntimeError:
                # Restore the trainer's last atomically committed runtime state after one transient fault.
                if smoke or attempt or not latest.exists() or (deadline and time.time() >= deadline):
                    raise
                time.sleep(5)
        saved = read(latest)
        if saved["steps"] <= 0 or not (out / "checkpoints" / f"master_{saved['label']}.msgpack").is_file():
            raise RuntimeError(f"Missing trained checkpoint for {arm}: {saved}")
    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        list(pool.map(one, ARMS))


def panel(config, root, dest, step, gpu, handle, seed, worlds, batch, horizon, deadline=None, identical=False):
    paths = {a: root / a / "checkpoints" / f"master_{step}.msgpack" for a in ARMS}
    if not all(path.exists() for path in paths.values()):
        raise FileNotFoundError(f"Missing matched model pair at {step}: {paths}")
    args = ["evaluate_fresh_epo.py", "--config", config, "--control", paths["ppo"],
            "--evo", paths["epo"], "--out", dest, "--steps", step, "--worlds", worlds,
            "--seed", seed, "--batch-size", batch, "--max-steps", horizon]
    if identical:
        args.append("--expect-identical")
    if not (dest / "summary.json").is_file():
        run(args, dest / "evaluation.log", [gpu], [handle], deadline)
    result = read(dest / "summary.json")
    if result.get("worlds") != worlds or result.get("attempts_per_world") != 1:
        raise RuntimeError(f"Incomplete paired evaluation in {dest}")
    return result


def validate(cfg, out, digest, devices, handles):
    base = out / "validation" / digest
    stamp = base / "passed.json"
    if stamp.exists():
        return read(stamp)
    work = base / str(time.time_ns())
    paired_train(out / "preset.json", work, devices, handles, smoke=True)
    ev = cfg["evaluation"]
    endpoints = {a: read(work / a / "latest.json") for a in ARMS}
    steps = endpoints["epo"]["steps"]
    if not steps or any(r["steps"] != steps or r["label"] != steps for r in endpoints.values()):
        raise ValueError(f"Smoke endpoints disagree: {endpoints}")
    # Native episode horizon was used for training. Reload both initial and trained master policies.
    def audit(x):
        name, step, gpu = x
        panel(out / "preset.json", work, work / name, step, gpu, handles[gpu], 419017, 4, 4, 8,
              identical=(step == 0))
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(audit, [("initial_check", 0, devices["ppo"][0]), ("reload_check", steps, devices["epo"][0])]))
    speeds = {a: read(work / a / "progress.json")["warm_sps"] for a in ARMS}
    realized = calibrated(cfg, speeds)
    proof = {"digest": digest, "full_size_smoke_steps": steps, "warm_sps": speeds,
             "matched_step_target": realized["online"]["max_steps"], "path": str(work), "at": utc(time.time())}
    write_json(stamp, proof)
    return proof


def validate_continuation(cfg, out, sources):
    from experiments.fresh_epo_extension_config import stage_completed_study

    parent = (ROOT / cfg["resume_study"]).resolve()
    recipe = read(parent / "recipe.json")
    for path, sha in recipe["sources"].items():
        if path != "experiments/fresh_epo_study.py" and sources.get(path) != sha:
            raise ValueError(f"Source study used different code in {path}")
    original = read(parent / "realized.json")
    if cfg["arms"] != original["arms"] or cfg["seed"] != original["seed"]:
        raise ValueError("Continuation must preserve the seed and GPU layout")
    old = original["online"]["max_steps"]
    online = cfg["online"]
    batch = online["num_envs"] * online["num_steps"]
    target = online["max_steps"]
    saves = online["checkpoints"]
    if not (saves == sorted(set(saves)) and old < saves[0] <= saves[-1] == target
            and all(step % batch == 0 for step in saves)):
        raise ValueError("Expected aligned checkpoint milestones after the parent")
    proof = {"source_study": str(parent), "starting_steps": old,
             "matched_step_target": target, "learning_rate": online["learning_rate"],
             "runtime": stage_completed_study(parent, out, cfg)}
    write_json(out / "continuation_verification.json", proof)
    return proof


def matched_steps(root):
    arms = [{int(p.stem.split("_", 1)[1]) for p in (root / a / "checkpoints").glob("master_*.msgpack")}
            for a in ARMS]
    return sorted((arms[0] & arms[1]) - {0})


def supervise(cfg, out, only_validate=False):
    digest, sources = fingerprint(cfg)
    recipe_file = out / "recipe.json"
    recipe = {"digest": digest, "sources": sources}
    if recipe_file.exists() and read(recipe_file) != recipe and (out / "budget.json").exists():
        raise ValueError("Active training recipe changed; refusing to resume with different source")
    for source in sources:
        dest = out / "source" / digest / source
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / source, dest)
    write_json(recipe_file, recipe)
    status_file = out / ("smoke_status.json" if only_validate else "status.json")
    def report(stage, **more):
        write_json(status_file, dict(pid=os.getpid(), recipe=digest, stage=stage, updated=utc(time.time()), **more))
    devices = cfg["arms"]
    all_devices = devices["epo"] + devices["ppo"]
    try:
        with reserve(all_devices, report) as handles:
            report("validating", devices=devices)
            resuming = bool(cfg.get("resume_study"))
            proof = (validate_continuation(cfg, out, sources) if resuming
                     else validate(cfg, out, digest, devices, handles))
            if fingerprint(cfg)[0] != digest:
                raise ValueError("Study implementation changed during validation")
            report("validated", benchmark=proof)
            if only_validate:
                return
            recipe = cfg if resuming else calibrated(cfg, proof["warm_sps"])
            effective = out / "realized.json"
            if effective.exists() and read(effective) != recipe:
                raise ValueError("Benchmark target has changed since launch")
            write_json(effective, recipe)
            target = recipe["online"]["max_steps"]
            batch = recipe["online"]["num_envs"] * recipe["online"]["num_steps"]
            ev = cfg["evaluation"]
            timing_file = out / "budget.json"
            if not timing_file.exists():
                start = time.time()
                end = start + 3600 * cfg["budget"]["max_hours"]
                write_json(timing_file, {"start": start, "deadline": end, "train_deadline":
                           end - cfg["budget"]["evaluation_reserve_minutes"] * 60, "steps_per_arm": target,
                           "calibration": proof, "step_slots_per_ppo_update": batch})
            timing = read(timing_file)
            deadline, train_deadline = timing["deadline"], timing["train_deadline"]
            def run_panel(dest, step, gpu, final=False):
                if fingerprint(cfg)[0] != digest:
                    raise RuntimeError("Evaluation implementation or recipe changed after validation")
                return panel(effective, out, dest, step, gpu, handles[gpu],
                             ev["final_seed" if final else "development_seed"],
                             ev["final_worlds" if final else "development_worlds"],
                             ev["batch_size"], ev["max_steps"], deadline)
            early = align(ev["early_checkpoint"], batch)
            limits = [target] if resuming else sorted({min(early, target), target})
            for limit in limits:
                if time.time() >= train_deadline:
                    break
                if fingerprint(cfg)[0] != digest:
                    raise RuntimeError("Trainer implementation or recipe changed after validation")
                report("training", target_per_arm=target, active_milestone=limit, timing=timing, devices=devices)
                paired_train(effective, out, devices, handles, stop_at=limit, deadline=train_deadline)
                if limit < target and limit in matched_steps(out) and time.time() < train_deadline:
                    report("development_evaluation", steps=limit, timing=timing)
                    run_panel(out / "evaluation" / f"dev_{limit}", limit, all_devices[0])
            candidates = matched_steps(out)
            if not candidates:
                raise RuntimeError("No matched nonzero milestone available for paired evaluation")
            final = max(candidates)
            final_dir = out / "evaluation" / "final"
            report("final_evaluation", actual_matched_steps=final, target_per_arm=target, timing=timing)
            run_panel(final_dir, final, all_devices[0], final=True)
            source_report = final_dir / "comparison.md"
            if source_report.is_file():
                shutil.copy2(source_report, out / "comparison.md")
            # Along with the early panel, retain a learning curve at each billion and the final endpoint.
            if resuming:
                devs = {*recipe["online"]["checkpoints"][1::2], final}
            else:
                devs = {align(100_000_000, batch), early, final}
                devs.update(align(k, batch) for k in range(1_000_000_000, final + 1, 1_000_000_000))
            pending = sorted((devs & set(candidates)) - {s for s in devs if
                             (out / "evaluation" / f"dev_{s}" / "summary.json").is_file()})
            warnings = []
            def work(slot):
                gpu = all_devices[slot]
                for step in pending[slot::len(all_devices) - 1]:
                    if time.time() >= deadline:
                        return ["Development panels exceeded time budget"]
                    run_panel(out / "evaluation" / f"dev_{step}", step, gpu)
                return []
            def gene_audit():
                path = out / "epo/checkpoints" / f"master_{final}.msgpack"
                dest = out / "gene_audit"
                if (dest / "summary.json").is_file():
                    return []
                run(["-m", "experiments.fresh_epo_gene_audit", "--config", effective,
                     "--learner", out / "epo", "--checkpoint", path, "--steps", final, "--out", dest],
                    dest / "audit.log", [all_devices[-1]], [handles[all_devices[-1]]], deadline)
                return []
            report("post_training_diagnostics", actual_matched_steps=final, target_per_arm=target, timing=timing)
            with ThreadPoolExecutor(max_workers=len(all_devices)) as pool:
                futures = [pool.submit(gene_audit)] + [pool.submit(work, i) for i in
                                                      range(min(len(pending), len(all_devices) - 1))]
                for future in futures:
                    try:
                        warnings.extend(future.result())
                    except Exception as exc:
                        warnings.append(str(exc))
            totals = {a: read(out / a / "latest.json")["steps"] for a in ARMS}
            report("complete", actual_matched_steps=final, trained_steps=totals, target_per_arm=target,
                   final_report=str(final_dir / "summary.json"), timing=timing, diagnostic_warnings=warnings)
    except Exception as exc:
        report("failed", error=repr(exc))
        raise


def entry(args, cfg):
    out = (args.out or ROOT / "concept_mapping/runs" / cfg["name"]).resolve()
    if args.smoke_gpu is not None or args.smoke_gpus:
        raise ValueError("Paired smoke uses the actual production GPU groups")
    prepare(cfg, out)
    if args.queue_worker:
        with os.fdopen(int(os.environ["FRESH_EPO_LOCK_FD"]), "a"):
            supervise(cfg, out)
        return
    if not (args.launch or args.smoke or args.queue):
        print(f"Prepared paired EPO/PPO study at {out}", flush=True)
        return
    with (out / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Paired supervisor already active at {out}", flush=True)
            return
        if args.smoke:
            supervise(cfg, out, only_validate=True)
            return
        if (out / "status.json").exists() and read(out / "status.json")["stage"] == "complete":
            print(f"Already complete: {out}", flush=True)
            return
        with (out / "supervisor.log").open("a") as log:
            command = [PYTHON, "-u", str(ROOT / "run_ppo_study.py"), "--config", str(out / "preset.json"),
                       "--out", str(out), "--queue-worker"]
            env = {**os.environ, "FRESH_EPO_LOCK_FD": str(lock.fileno()), "WANDB_MODE": "offline"}
            proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(lock.fileno(),))
        write_json(out / "launch.json", dict(pid=proc.pid, at=utc(time.time()), command=command))
        print(f"Detached matched EPO/PPO supervisor {proc.pid} at {out}", flush=True)
