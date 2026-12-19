"""Extend an active paired study at its first scheduled evaluation boundary."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

from experiments.fresh_epo_archive import archive_latest, verify_archives
from experiments.fresh_epo_extension_config import prepare_extension, migrate_arm
from experiments.fresh_epo_handoff import retire_at_handoff
from experiments.fresh_epo_study import ARMS, align, fingerprint, paired_train, panel
from experiments.trajectory_concepts_study import utc
from run_reward_shaped_architectures import ROOT, write_json
from run_trail_epo_study import read, reserve, run


def same_or_create(path, value):
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Extension input changed at {path}")
    else:
        write_json(path, value)


def supervise(study, request):
    ext = study / "extension"
    old_config = study / "realized.json"
    original = read(old_config)
    extended = prepare_extension(study, request)
    config = ext / "realized.json"
    same_or_create(config, extended)
    devices = extended["arms"]
    gpus = devices["epo"] + devices["ppo"]
    ev = extended["evaluation"]
    batch = extended["online"]["num_envs"] * extended["online"]["num_steps"]
    target = extended["online"]["max_steps"]
    handoff = request["handoff_steps"]
    milestones = [align(n, batch) for n in range(request["checkpoint_interval"],
                                                  request["fixed_target_steps"] + 1, request["checkpoint_interval"])]
    if not milestones or milestones[0] != handoff or milestones[-1] != target:
        raise ValueError("Extension and archive milestones disagree")

    def check_source():
        digest, sources = fingerprint(read(study / "preset.json"))
        if read(study / "recipe.json") != {"digest": digest, "sources": sources}:
            raise RuntimeError("The original study's training or evaluation source has changed")

    def report(stage, **fields):
        info = dict(stage=stage, pid=os.getpid(), updated=utc(time.time()), target_per_arm=target,
                    checkpoint_interval=request["checkpoint_interval"], config=str(config),
                    original_start=read(study / "budget.json")["start"], **fields)
        write_json(ext / "status.json", info)
        write_json(study / "status.json", info)

    def eval_panel(cfg, step, gpu, handles, final=False):
        dest = study / "evaluation" / ("final" if final else f"dev_{step}")
        phase = "final" if final else "development"
        return panel(cfg, study, dest, step, gpu, handles[gpu], ev[f"{phase}_seed"],
                     ev[f"{phase}_worlds"], ev["batch_size"], ev["max_steps"])

    check_source()
    # The retiring worker's children keep their inherited GPU locks while they
    # finish the current segment. Only this successor may supervise new segments.
    retire_at_handoff(study, handoff)
    with (study / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        report("waiting_for_handoff_checkpoints", devices=devices, active_milestone=handoff)
        def waiting(stage, **fields):
            report("waiting_for_training_devices", devices=devices, **fields)
        with reserve(gpus, waiting) as handles:
            check_source()
            for arm in ARMS:
                latest = read(study / arm / "latest.json")
                if latest["steps"] < handoff:
                    # A first-segment failure can be restored from the original saved state.
                    paired_train(old_config, study, devices, handles, stop_at=handoff)
                    break
            migrated = ext / "migration_complete.json"
            if not migrated.exists():
                for arm in ARMS:
                    archive_latest(study, arm, {handoff})
                    verify_archives(study, arm, {handoff})
                report("development_evaluation", steps=handoff, devices=devices)
                eval_panel(old_config, handoff, gpus[0], handles)
                for arm in ARMS:
                    migrate_arm(study, arm, original, extended, handoff)
                write_json(migrated, {"steps": handoff, "arms": list(ARMS)})
            check_source()
            report("training", devices=devices, active_milestone=target)
            with ThreadPoolExecutor(max_workers=1) as pool:
                training = pool.submit(paired_train, config, study, devices, handles, stop_at=target)
                while True:
                    for arm in ARMS:
                        archive_latest(study, arm, milestones)
                    if wait([training], timeout=10).done:
                        training.result()
                        break
            for arm in ARMS:
                archive_latest(study, arm, milestones)
                verify_archives(study, arm, milestones, deep=True)
                if read(study / arm / "latest.json")["steps"] != target:
                    raise RuntimeError(f"{arm} stopped short of {target}")
            check_source()
            report("final_evaluation", actual_matched_steps=target)
            eval_panel(config, target, gpus[0], handles, final=True)
            shutil.copy2(study / "evaluation/final/comparison.md", study / "comparison.md")
            report("post_training_diagnostics", actual_matched_steps=target)
            devs = [align(100_000_000, batch), *[s for i, s in enumerate(milestones, 1) if i % 2 == 0]]

            def dev_curve(slot):
                for step in devs[slot::(len(gpus) - 1)]:
                    eval_panel(old_config if step <= handoff else config, step, gpus[slot], handles)

            audit = study / "gene_audit"
            with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
                jobs = [pool.submit(dev_curve, i) for i in range(len(gpus)-1)]
                if not (audit / "summary.json").exists():
                    command = ["-m", "experiments.fresh_epo_gene_audit", "--config", config,
                               "--learner", study / "epo", "--checkpoint",
                               study / "epo/checkpoints" / f"master_{target}.msgpack",
                               "--steps", target, "--out", audit]
                    jobs.append(pool.submit(run, command, audit / "audit.log", [gpus[-1]], [handles[gpus[-1]]]))
                for job in jobs:
                    job.result()
            report("complete", actual_matched_steps=target, final_report=str(study / "evaluation/final/summary.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--worker", action="store_true")
    args = parser.parse_args()
    request = read(args.config)
    study = ROOT / "concept_mapping/runs" / request["study"]
    ext = study / "extension"
    ext.mkdir(exist_ok=True)
    same_or_create(ext / "request.json", request)
    if (ext / "status.json").exists() and read(ext / "status.json")["stage"] == "complete":
        return
    with (ext / "worker.lock").open("a") as lock:
        if not args.worker:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print("The extension supervisor is already running.")
                return
            with (ext / "supervisor.log").open("a") as log:
                command = [sys.executable, "-u", "-m", "experiments.extend_fresh_epo",
                           "--config", str(ext / "request.json"), "--worker"]
                env = {**os.environ, "EXTENSION_LOCK_FD": str(lock.fileno()), "WANDB_MODE": "offline"}
                proc = subprocess.Popen(command, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                        stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                        pass_fds=(lock.fileno(),))
                write_json(ext / "launch.json", dict(command=command, pid=proc.pid, at=utc(time.time())))
                print(f"Started extension supervisor {proc.pid}")
            return
        with os.fdopen(int(os.environ["EXTENSION_LOCK_FD"]), "a"):
            for attempt in (1, 2, 3):
                try:
                    supervise(study, request)
                    return
                except Exception as exc:
                    stamp = utc(time.time())
                    write_json(ext / f"error_{attempt}.json", {"error": repr(exc), "updated": stamp})
                    traceback.print_exc()
                    if attempt == 3:
                        receipt = ext / "handoff.json"
                        if receipt.exists() and read(receipt)["stage"] == "retired":
                            failure = dict(stage="failed", error=repr(exc), pid=os.getpid(), updated=stamp)
                            write_json(ext / "status.json", failure)
                            write_json(study / "status.json", failure)
                        raise
                    time.sleep(20)


if __name__ == "__main__":
    main()
