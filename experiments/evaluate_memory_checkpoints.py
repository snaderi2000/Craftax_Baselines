"""Evaluate trained memory cores on spare GPUs while their paired PPO runs continue."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from experiments.gtrxl_study import reserved_gpu
from experiments.trajectory_concepts_study import affinity, utc
from run_reward_shaped_architectures import ROOT, PYTHON, environment, write_json


def run(study, seed, gpu):
    preset = study / "preset.json"
    config = json.loads(preset.read_text())
    if seed not in config["seeds"] or gpu in {g for group in config["gpus_by_arm"].values() for g in group}:
        raise ValueError("Select a training seed and a separate evaluation GPU")
    out = study / "intermediate_memory_tests" / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "worker.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pending = [(arm, milestone) for milestone in (0, 100_000_000) for arm in config["arms"]]
        if 100_000_000 not in config["online"]["checkpoints"]:
            raise ValueError("Missing 100M checkpoint in this study")
        def status(stage, **fields):
            write_json(out / "status.json", dict(stage=stage, pid=os.getpid(), gpu=gpu,
                       seed=seed, pending=pending, updated=utc(time.time()), **fields))
        try:
            while pending:
                primary = json.loads((study / "status.json").read_text())
                advanced = False
                for arm, milestone in pending.copy():
                    job = study / f"{arm}_{seed}"
                    intact = job / "evaluation" / str(milestone) / "summary.json"
                    erased = job / "evaluation" / f"erased_{milestone}" / "summary.json"
                    if not erased.exists() and not intact.exists():
                        arm_status = primary["jobs"][job.name]
                        if arm_status["state"] in {"complete", "failed"} or primary["stage"] in {"failed", "incomplete"}:
                            raise RuntimeError(f"Missing intact evaluation for {job.name} at {milestone:,}")
                        continue
                    if not erased.exists():
                        status("waiting_for_gpu", arm=arm, milestone=milestone)
                        with reserved_gpu(gpu) as lock, (out / f"{arm}_{milestone}.log").open("a") as log:
                            args = ["taskset", "--cpu-list", affinity(gpu), PYTHON, "-u", "-m",
                                    "experiments.gtrxl_ppo", "--config", str(preset), "--arm", arm,
                                    "--seed", str(seed), "--out", str(job), "--require-gpu",
                                    "--evaluate", "erased", "--at-steps", str(milestone)]
                            status("evaluating_erased_memory", arm=arm, milestone=milestone)
                            subprocess.run(args, cwd=ROOT, env={**environment(gpu), "JAX_PLATFORMS": "cuda"},
                                           pass_fds=(lock.fileno(),), stdout=log, stderr=subprocess.STDOUT, check=True)
                    if not erased.is_file():
                        raise RuntimeError(f"Missing evaluation output at {erased}")
                    pending.remove((arm, milestone))
                    advanced = True
                if pending and not advanced:
                    status("waiting_for_checkpoint")
                    time.sleep(20)
            status("complete")
        except Exception as e:
            status("failed", error=str(e))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--gpu", required=True, type=int)
    args = parser.parse_args()
    run(args.study.resolve(), args.seed, args.gpu)
