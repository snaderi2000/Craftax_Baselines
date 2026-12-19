"""Coordinate matched memory replacements through the shared PPO study entry point."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time

from cap_reward_shaped_runs import try_evaluation_lock
from experiments.trajectory_concepts_study import affinity, gpu_is_idle, utc
from run_reward_shaped_architectures import ROOT, PYTHON, checkpoint_ready, environment, write_json


ARMS = ("gtrxl", "sru", "fresh_sru")


def tasks(cfg):
    return [(arm, seed, gpu) for arm in cfg["arms"]
            for seed, gpu in zip(cfg["seeds"], cfg["gpus_by_arm"][arm], strict=True)]


def prepare(cfg, out):
    parent = ROOT / cfg["parent_checkpoint"]
    parent_cfg = json.loads((ROOT / cfg["parent_config"]).read_text())
    if not checkpoint_ready(parent) or parent_cfg.get("SRU_FADING_TRAIL") != "trail":
        raise ValueError("A completed trail SRU checkpoint is required")
    jobs = tasks(cfg)
    if set(cfg["arms"]) != set(ARMS) or len(set(x[2] for x in jobs)) != len(jobs):
        raise ValueError("Each paired run needs a separate GPU")
    online = cfg["online"]
    if sorted(set(online["checkpoints"])) != online["checkpoints"] or online["checkpoints"][-1] != online["max_steps"]:
        raise ValueError("Checkpoints must increase through the final budget")
    path = out / "preset.json"
    if path.exists() and json.loads(path.read_text()) != cfg:
        raise ValueError("Study directory belongs to a different experiment")
    write_json(path, cfg)
    (out / "PLAN.md").write_text(
        "# Does GTrXL improve memory in Craftax Classic?\n\n"
        f"Start from the {int(parent.name):,}-step fading-footprint SRU. All three arms use "
        "the checkpoint's observation encoder, trail, motion inputs, current-observation bypass "
        "and actor–critic heads. Those shared weights are frozen. The intervention replaces "
        "the recurrent core with one GTrXL block and a projection back to the original head width. "
        "The two controls keep the trained SRU or initialize a fresh SRU. No teacher recurrence "
        "is available to the transformer during PPO or evaluation.\n\n"
        f"Each arm gets {online['distill_steps']:,} teacher interactions followed by "
        f"{online['max_steps']:,} PPO interactions, rounded up to the final complete update. "
        f"Use matched seeds {cfg['seeds']}, fresh Adam, constant PPO learning rate "
        f"{online['learning_rate']:.1e}, gamma {online['gamma']} and GAE lambda {online['gae_lambda']}. "
        "All arms retain the checkpoint's reward and observation settings.\n\n"
        f"Evaluate before and after transfer and during PPO. The primary endpoint is all 22 "
        f"achievements on the same {online['eval_worlds']:,} full-length worlds at the final checkpoint. "
        "Record wins, diamond, and plant. Measure dependence on learned history by running the "
        "same checkpoint with its core memory cleared every decision. Footprints and the current "
        "observation remain available. Report both seeds and paired uncertainty over worlds. "
        "The initially random cores use different parameter counts. Differences apply to these "
        "specific memory configurations and training budget.\n")


def sources(cfg):
    parent_repo = str(Path(cfg["parent_config"]).parents[2] / "trainer")
    files = ["run_ppo_study.py", "run_reward_shaped_architectures.py", "cap_reward_shaped_runs.py",
             "experiments/trajectory_concepts_study.py", "experiments/trajectory_concepts_ppo.py",
             "experiments/trajectory_concepts_report.py", cfg["parent_config"]]
    files += [str(p.relative_to(ROOT)) for p in sorted((ROOT / "experiments").glob("gtrxl*.py"))]
    files += [str(p.relative_to(ROOT)) for p in sorted(ROOT.glob("test_gtrxl*.py"))]
    for f in ("ppo_rnn_og.py", "models/sru_gru.py", "symbolic_motion_inputs.py",
              "symbolic_episode_memory.py", "fused_sru.py", "sparse_resets.py", "wrappers.py"):
        candidate = Path(parent_repo) / f
        if (ROOT / candidate).is_file():
            files.append(str(candidate))
    return {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}


def key(cfg):
    return hashlib.sha256(json.dumps([cfg, sources(cfg)], sort_keys=True).encode()).hexdigest()


@contextmanager
def reserved_gpu(gpu):
    while True:
        handle = try_evaluation_lock(gpu)
        if handle:
            try:
                if gpu_is_idle(gpu):
                    yield handle
                    return
            finally:
                handle.close()
        time.sleep(10)


def trainer(out, destination, arm, seed, gpu, smoke, on_start=None):
    destination.mkdir(parents=True, exist_ok=True)
    args = ["taskset", "--cpu-list", affinity(gpu), PYTHON, "-u", "-m", "experiments.gtrxl_ppo",
            "--config", str(out / "preset.json"), "--arm", arm, "--seed", str(seed),
            "--out", str(destination), "--require-gpu"]
    if smoke:
        args.append("--smoke")
    with reserved_gpu(gpu) as handle, (destination / "trainer.log").open("a") as log:
        log.write(f"\n{utc(time.time())} {args!r}\n")
        log.flush()
        proc = subprocess.Popen(args, cwd=ROOT, env={**environment(gpu), "JAX_PLATFORMS": "cuda"},
                                pass_fds=(handle.fileno(),), stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT)
        if on_start:
            on_start(proc.pid)
        code = proc.wait()
    if code:
        raise RuntimeError(f"{arm} exited {code}. See {destination / 'trainer.log'}")


def validate(cfg, out):
    digest = key(cfg)
    validation = out / "validation" / digest
    validation.mkdir(parents=True, exist_ok=True)
    stamp = validation / "passed.json"
    if stamp.exists():
        return digest
    attempt = validation / str(time.time_ns())
    attempt.mkdir()
    with (attempt / "core_tests.log").open("w") as log:
        subprocess.run(["taskset", "--cpu-list", affinity(None, smoke=True), PYTHON,
                        "-m", "unittest", "-v", "test_gtrxl_memory"], cwd=ROOT,
                       env={**environment([]), "JAX_PLATFORMS": "cpu"},
                       check=True, stdout=log, stderr=subprocess.STDOUT)
    with ThreadPoolExecutor(max_workers=len(ARMS)) as pool:
        runs = [pool.submit(trainer, out, attempt / arm, arm, cfg["seeds"][0],
                            cfg["gpus_by_arm"][arm][0], True) for arm in ARMS]
        for run in runs:
            run.result()
    if key(cfg) != digest:
        raise RuntimeError("Experiment sources changed during validation")
    write_json(stamp, dict(completed=utc(time.time()), attempt=str(attempt), sources=sources(cfg)))
    return digest


def supervise(cfg, out):
    from experiments.gtrxl_report import report
    with (out / "supervisor.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = tasks(cfg)
        state = dict(stage="validating", pid=os.getpid(),
                     jobs={f"{a}_{s}": {"gpu": g, "state": "queued"} for a, s, g in jobs})
        mutex = threading.Lock()

        def save():
            state["updated"] = utc(time.time())
            write_json(out / "status.json", state)

        def mark(name, stage, **fields):
            with mutex:
                state["jobs"][name].update(state=stage, **fields)
                save()

        def worker(arm, seed, gpu):
            name = f"{arm}_{seed}"
            mark(name, "waiting_for_gpu")
            trainer(out, out / name, arm, seed, gpu, False, lambda pid: mark(name, "running", pid=pid))
            mark(name, "complete")

        save()
        try:
            state["validation"] = validate(cfg, out)
            snapshot = out / "source"
            for f in sources(cfg):
                target = snapshot / f
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / f, target)
            state["stage"] = "running"
            save()
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                pending = {pool.submit(worker, *job): f"{job[0]}_{job[1]}" for job in jobs}
                while pending:
                    finished, _ = wait(pending, timeout=60, return_when=FIRST_COMPLETED)
                    for future in finished:
                        name = pending.pop(future)
                        if future.exception():
                            mark(name, "failed", error=str(future.exception()))
                    report(out)
            state["stage"] = "complete" if all(j["state"] == "complete" for j in state["jobs"].values()) else "incomplete"
            save()
            report(out)
        except Exception as exc:
            state.update(stage="failed", error=str(exc))
            save()
            raise


def entry(args, cfg):
    out = (args.out or ROOT / "concept_mapping/runs" / cfg["name"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.queue_worker:
        supervise(cfg, out)
        return
    with (out / "launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepare(cfg, out)
        if args.smoke:
            print("Validation complete", validate(cfg, out), flush=True)
        elif args.queue or args.launch:
            status = json.loads((out / "status.json").read_text()) if (out / "status.json").exists() else {}
            if (out / "launch.json").exists() and status.get("stage") not in {"failed", "incomplete"}:
                print(f"Already registered: {out}", flush=True)
                return
            with (out / "supervisor.log").open("a") as log:
                proc = subprocess.Popen([PYTHON, "-u", str(ROOT / "run_ppo_study.py"), "--config",
                    str(out / "preset.json"), "--out", str(out), "--queue-worker"],
                    cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                    start_new_session=True)
            write_json(out / "launch.json", {"pid": proc.pid, "time": utc(time.time())})
            print(f"Detached memory study supervisor {proc.pid}: {out}", flush=True)
        else:
            print(f"Prepared study: {out}", flush=True)
