"""Schedule the paired wide GTrXL pilot after its SRU control GPUs are released."""
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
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
from experiments.gtrxl_study import sources
from experiments.trajectory_concepts_study import affinity, gpu_is_idle, utc
from run_reward_shaped_architectures import ROOT, PYTHON, checkpoint_ready, environment, write_json


def read(path):
    return json.loads(path.read_text())


def source_manifest(cfg):
    result = sources(cfg)
    reload_stamp = ROOT / cfg["comparison_study"] / "validation/width512_2gpu_reload.json"
    for path in (*read(reload_stamp)["source_sha256"], "experiments/wide_gtrxl_study.py",
                 "experiments/wide_gtrxl_report.py"):
        result[path] = hashlib.sha256((ROOT / path).read_bytes()).hexdigest()
    return result


def prepare(cfg, out):
    old = ROOT / cfg["comparison_study"]
    previous = read(old / "preset.json")
    for key in ("parent_checkpoint", "parent_config", "seeds"):
        if cfg[key] != previous[key]:
            raise ValueError(f"Mismatch with the comparison study: {key}")
    expected = dict(previous["online"], width=512, max_steps=100_000_000,
                    checkpoints=[10_000_000, 100_000_000], eval_worlds=512)
    if cfg["online"] != expected or not checkpoint_ready(ROOT / cfg["parent_checkpoint"]):
        raise ValueError("Pilot requires the matched evaluation panel, settings, and original checkpoint")
    if cfg["gpus_by_seed"] != {"81": [4, 5], "82": [6, 7]} or cfg["arms"] != ["gtrxl"]:
        raise ValueError("Unexpected GPU assignment for the cutover")
    preset = out / "preset.json"
    if preset.exists() and read(preset) != cfg:
        raise ValueError(f"Another study already uses {out}")
    write_json(preset, cfg)


def validate(cfg, out):
    old = ROOT / cfg["comparison_study"]
    evidence = old / "validation/width512_2gpu_probe.json"
    result = read(evidence)
    if (result["stage"], result["gpu_count"], result["width"], result["global_environments"],
        result["rollout_length"]) != ("complete", 2, 512, 512, 64) or result["ppo_updates"] < 2:
        raise ValueError("The wide production-batch validation run is incomplete")
    manifest = source_manifest(cfg)
    reload_stamp = old / "validation/width512_2gpu_reload.json"
    reload = read(reload_stamp)
    if not (reload["passed"] and reload["width"] == 512 and reload["gpu_count"] == 2
            and reload["global_environments"] == 512 and reload["ppo_steps"] >= 2 * 32768
            and reload["matched_reload_worlds"] > 0):
        raise ValueError("Missing real-checkpoint verification for the two-device pilot")
    for path, digest in reload["source_sha256"].items():
        if manifest[path] != digest:
            raise ValueError(f"The validated PPO implementation changed: {path}")
    validation = out / "validation"
    validation.mkdir(exist_ok=True)
    shutil.copy2(evidence, validation / evidence.name)
    shutil.copy2(reload_stamp, validation / reload_stamp.name)
    passed = dict(sources=manifest, paired_device_benchmark=str(evidence),
                  parent_checkpoint=cfg["parent_checkpoint"], step_slots_per_update=512 * 64,
                  actual_final_steps=100_007_936, validated_at=utc(time.time()))
    write_json(validation / "passed.json", passed)
    return passed


def released(old, seed):
    if seed == 81:
        paths = [old / "cutover_100m" / f"fresh_sru_{s}.json" for s in (81, 82)]
        return all(p.is_file() and read(p)["stage"] == "stopped" for p in paths)
    for s in (81, 82):
        path = old / "intermediate_memory_tests" / str(s) / "status.json"
        if not path.exists():
            return False
        stage = read(path)["stage"]
        if stage == "failed":
            raise RuntimeError(f"The preceding evaluator {path} requires attention")
        if stage != "complete":
            return False
    return True


@contextmanager
def reserve_pair(devices):
    while True:
        with ExitStack() as group:
            handles = []
            for gpu in sorted(devices):
                handle = try_evaluation_lock(gpu)
                if handle is None:
                    break
                handles.append(group.enter_context(handle))
            if len(handles) == len(devices) and all(gpu_is_idle(gpu) for gpu in devices):
                yield [h.fileno() for h in handles]
                return
        time.sleep(5)


def completed(job):
    latest = job / "latest.json"
    return latest.is_file() and read(latest)["stage"] == "complete" and all(
        (job / "evaluation" / marker / "summary.json").is_file()
        for marker in ("initial", "0", "10000000", "100000000", "erased_100000000"))


def supervise(cfg, out):
    from experiments.wide_gtrxl_report import report
    old = ROOT / cfg["comparison_study"]
    manifest = read(out / "validation/passed.json")["sources"]
    state = dict(stage="running", pid=os.getpid(), jobs={
        f"gtrxl_{s}": dict(state="queued", devices=cfg["gpus_by_seed"][str(s)]) for s in cfg["seeds"]})
    mutex = threading.Lock()

    def put(name=None, **values):
        with mutex:
            (state["jobs"][name] if name else state).update(values)
            state["updated"] = utc(time.time())
            write_json(out / "status.json", state)

    def run(seed):
        name = f"gtrxl_{seed}"
        devices = cfg["gpus_by_seed"][str(seed)]
        job = out / name
        job.mkdir(exist_ok=True)
        put(name, state="waiting_for_fresh_sru_stops" if seed == 81 else "waiting_for_memory_evaluations")
        while not released(old, seed):
            time.sleep(5)
        put(name, state="waiting_for_gpu_pair")
        with reserve_pair(devices) as fds:
            if not completed(job):
                if source_manifest(cfg) != manifest:
                    raise RuntimeError("Wide study sources changed after validation")
                args = ["taskset", "--cpu-list", ",".join(affinity(gpu) for gpu in devices),
                        PYTHON, "-u", "-m", "experiments.gtrxl_ppo", "--config",
                        str(out / "preset.json"), "--arm", "gtrxl", "--seed", str(seed),
                        "--out", str(job), "--require-gpu"]
                with (job / "trainer.log").open("a") as log:
                    log.write(f"\n{utc(time.time())} {args!r}\n")
                    log.flush()
                    proc = subprocess.Popen(args, cwd=ROOT, env={**environment(devices), "JAX_PLATFORMS": "cuda"},
                                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                            pass_fds=fds)
                    put(name, state="running", pid=proc.pid, started=utc(time.time()))
                    if proc.wait() or not completed(job):
                        raise RuntimeError(f"Trainer did not complete. See {job / 'trainer.log'}")
        put(name, state="complete", finished=utc(time.time()))

    put()
    try:
        with ThreadPoolExecutor(max_workers=len(cfg["seeds"])) as pool:
            pending = {pool.submit(run, seed): f"gtrxl_{seed}" for seed in cfg["seeds"]}
            while pending:
                done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
                for future in done:
                    name = pending.pop(future)
                    if future.exception():
                        put(name, state="failed", error=str(future.exception()))
                report(out)
        stage = "complete" if all(j["state"] == "complete" for j in state["jobs"].values()) else "incomplete"
        put(stage=stage)
        report(out)
    except Exception as exc:
        put(stage="failed", error=str(exc))
        raise


def entry(args, cfg):
    from experiments.wide_gtrxl_report import report
    out = (args.out or ROOT / "concept_mapping/runs" / cfg["name"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.queue_worker:
        # Parent passes its already locked file descriptor through fork+exec.
        inherited = os.environ.get("WIDE_GTRXL_SUPERVISOR_FD")
        with (os.fdopen(int(inherited)) if inherited else (out / "supervisor.lock").open("a")) as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            supervise(cfg, out)
        return
    with (out / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if read(out / "preset.json") != cfg:
                raise ValueError(f"Another study is running in {out}")
            print(f"Already queued: {out}", flush=True)
            return
        prepare(cfg, out)
        if not (args.launch or args.queue or args.smoke):
            report(out)
            print(f"Prepared {out}", flush=True)
            return
        stamp = validate(cfg, out)
        if args.smoke:
            print(f"Verified paired-device training evidence in {out / 'validation'}", flush=True)
            return
        if all(completed(out / f"gtrxl_{seed}") for seed in cfg["seeds"]):
            report(out)
            print(f"Already complete: {out}", flush=True)
            return
        for path in stamp["sources"]:
            dest = out / "source" / path
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / path, dest)
        report(out)
        with (out / "supervisor.log").open("a") as log:
            proc = subprocess.Popen([PYTHON, "-u", str(ROOT / "run_ppo_study.py"), "--config",
                str(out / "preset.json"), "--out", str(out), "--queue-worker"], cwd=ROOT,
                env={**os.environ, "WIDE_GTRXL_SUPERVISOR_FD": str(lock.fileno())}, pass_fds=(lock.fileno(),),
                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        write_json(out / "launch.json", dict(pid=proc.pid, time=utc(time.time()), preset=str(out / "preset.json")))
        print(f"Detached wide GTrXL supervisor {proc.pid} at {out}", flush=True)
