"""Queue one synchronous population on all assigned GPUs via run_ppo_study.py."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from cap_reward_shaped_runs import try_evaluation_lock
from experiments.trajectory_concepts_study import affinity, cpu_env, utc
from run_reward_shaped_architectures import PYTHON, ROOT, checkpoint_ready, environment, write_json


def read(path):
    return json.loads(path.read_text())


def prepare(cfg, out):
    online = cfg["online"]
    budget = cfg["budget"]
    evaluation = cfg["evaluation"]
    devices = cfg["gpus"]
    if not devices or len(set(devices)) != len(devices) or min(devices) < 0:
        raise ValueError("GPU IDs must be distinct nonnegative integers")
    if online["num_envs"] % (len(devices) * online["minibatches"]):
        raise ValueError("PPO environments must divide evenly across replicas and minibatches")
    if not 0 < budget["evaluation_reserve_minutes"] < budget["max_hours"] * 60:
        raise ValueError("Budget must include positive training and final evaluation time")
    if (online["checkpoints"] != sorted(set(online["checkpoints"])) or
            not online["checkpoints"] or online["checkpoints"][-1] != online["max_steps"] or
            evaluation["early_checkpoint"] not in online["checkpoints"]):
        raise ValueError("Expected increasing milestones, an early evaluation, and a final cap")
    if len({cfg["seed"], evaluation["development_seed"], evaluation["final_seed"]}) != 3:
        raise ValueError("Training and evaluation seeds must be distinct")
    if not checkpoint_ready(ROOT / cfg["parent_checkpoint"]):
        raise FileNotFoundError(cfg["parent_checkpoint"])
    if read(ROOT / cfg["parent_config"]).get("SRU_FADING_TRAIL") != "trail":
        raise ValueError("Expected a trained fading-footprint SRU parent")
    out.mkdir(parents=True, exist_ok=True)
    preset = out / "preset.json"
    if preset.exists() and read(preset) != cfg:
        raise ValueError(f"A different study already exists at {out}")
    if not preset.exists():
        write_json(preset, cfg)


def source_hashes(cfg):
    archived = Path(cfg["parent_config"]).parents[2] / "trainer"
    files = ["train_trail_epo.py", "evaluate_trail_epo.py", "run_trail_epo_study.py",
             "run_ppo_study.py", "run_reward_shaped_architectures.py", "cap_reward_shaped_runs.py",
             "experiments/trajectory_concepts_ppo.py", "experiments/trajectory_concepts_study.py",
             "experiments/gtrxl_ppo.py", cfg["parent_config"]]
    files.extend(str(archived / name) for name in ("ppo_rnn_og.py", "fused_sru.py", "sparse_resets.py",
                 "symbolic_fading_trail.py", "symbolic_motion_inputs.py", "symbolic_map_memory.py",
                 "wrappers.py", "models/sru_gru.py"))
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}


def freeze_recipe(cfg, out):
    sources = source_hashes(cfg)
    digest = hashlib.sha256(json.dumps([cfg, sources], sort_keys=True).encode()).hexdigest()
    path = out / "recipe.json"
    identity = dict(digest=digest, sources=sources)
    if path.exists() and read(path) == identity:
        return digest
    if (out / "learner/configuration.json").exists():
        raise ValueError("A learner at this location already used different source or settings")
    for name in sources:
        dest = out / "source" / digest / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, dest)
    write_json(path, identity)
    return digest


def availability(devices):
    cmd = ["nvidia-smi", "--query-gpu=index,name,memory.free,utilization.gpu", "--format=csv,noheader"]
    result = subprocess.run(cmd, text=True, capture_output=True, check=True, timeout=20)
    busy = {}
    seen = set()
    for line in result.stdout.splitlines():
        index, _, memory, utilization = line.split(",")
        gpu = int(index)
        if gpu in devices:
            seen.add(gpu)
            free = int(memory.split()[0])
            load = int(utilization.split()[0])
            if free < 14500 or load > 10:
                busy[gpu] = dict(free_mib=free, utilization_pct=load)
    if seen != set(devices):
        raise RuntimeError(f"Missing NVIDIA devices: {set(devices) - seen}")
    return busy


@contextmanager
def reserve(devices, publish):
    while True:
        with ExitStack() as locks:
            handles = {}
            for gpu in sorted(devices):
                handle = try_evaluation_lock(gpu)
                if handle is not None:
                    handles[gpu] = locks.enter_context(handle)
            try:
                busy = availability(devices)
            except (OSError, subprocess.SubprocessError) as error:
                # A transient nvidia-smi failure must never admit a job.
                busy = {"query_error": str(error)}
            if len(handles) == len(devices) and not busy:
                yield {gpu: handle.fileno() for gpu, handle in handles.items()}
                return
            publish("waiting_for_devices", locked_elsewhere=sorted(set(devices) - handles.keys()), busy=busy)
        time.sleep(30)


def run(command, log_path, devices, fds=(), deadline=None):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if devices:
        env = dict(environment(devices), JAX_PLATFORMS="cuda")
        cpus = ",".join(affinity(gpu) for gpu in devices)
    else:
        env = cpu_env()
        cpus = affinity(None, smoke=True)
    cmd = ["taskset", "--cpu-list", cpus, PYTHON, "-u", *map(str, command)]
    with log_path.open("a") as log:
        print(utc(time.time()), cmd, file=log, flush=True)
        with subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                              stderr=subprocess.STDOUT, pass_fds=tuple(fds)) as proc:
            try:
                code = proc.wait(timeout=None if deadline is None else max(.01, deadline - time.time()))
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise TimeoutError(f"Deadline exceeded; see {log_path}") from None
        if code:
            raise RuntimeError(f"Command exited {code}; see {log_path}")


def train(out, job, devices, fds=(), *, smoke=False, deadline=None, stop_at=None):
    args = ["train_trail_epo.py", "--config", out / "preset.json", "--out", job]
    if devices:
        args.append("--require-gpu")
    if smoke:
        args.append("--smoke")
    if deadline is not None:
        args.extend(["--deadline", deadline])
    if stop_at is not None:
        args.extend(["--stop-at", stop_at])
    run(args, job / "training.log", devices, fds, None if deadline is None else deadline + 180)
    record = read(job / "latest.json")
    checkpoint = job / "checkpoints" / f"master_{record['label']}.msgpack"
    if not checkpoint.is_file() or record["steps"] <= 0:
        raise RuntimeError(f"Trainer did not export a deployable master: {job}")
    if (stop_at is None and record["stage"] != "complete"):
        raise RuntimeError(f"Trainer exited without final completion: {record}")
    return checkpoint


def evaluate(out, checkpoint, destination, devices, fds, seed, worlds, batch, horizon,
             *, identical=False, deadline=None):
    args = ["evaluate_trail_epo.py", "--config", out / "preset.json", "--checkpoint", checkpoint,
            "--out", destination, "--seed", seed, "--worlds", worlds, "--batch-size", batch,
            "--max-steps", horizon]
    if identical:
        args.append("--expect-identical")
    run(args, destination / "evaluation.log", devices, fds, deadline)
    summary = read(destination / "summary.json")
    if summary["worlds"] != worlds or summary["attempts_per_world"] != 1:
        raise RuntimeError(f"Evaluation incomplete at {destination}")
    return summary


def smoke(out, recipe, devices, fds):
    directory = out / "validation" / recipe / ("gpu" if devices else "cpu")
    stamp = directory / "passed.json"
    if stamp.exists():
        return
    job = directory / str(time.time_ns())
    final = train(out, job, devices, fds, smoke=True)
    eval_devices = devices[:1]
    eval_fds = fds[:1]
    initial = job / "checkpoints/master_0.msgpack"
    evaluate(out, initial, job / "initial", eval_devices, eval_fds, 739117, 2, 2, 4, identical=True)
    evaluate(out, final, job / "reloaded", eval_devices, eval_fds, 739117, 2, 2, 4)
    write_json(stamp, dict(at=utc(time.time()), devices=devices, attempt=str(job)))


def supervise(cfg, out, validate_only=False):
    recipe = freeze_recipe(cfg, out)
    devices = cfg["gpus"]
    previous = read(out / "status.json") if (out / "status.json").exists() else {}
    state = dict(pid=os.getpid(), devices=devices, recipe=recipe,
                 queued=previous.get("queued", utc(time.time())))
    status_file = out / ("smoke_status.json" if validate_only else "status.json")

    def publish(stage, **details):
        write_json(status_file, dict(state, stage=stage, updated=utc(time.time()), **details))

    try:
        publish("cpu_smoke")
        smoke(out, recipe, [], [])
        with reserve(devices, publish) as fd_by_gpu:
            fds = [fd_by_gpu[gpu] for gpu in devices]
            publish("eight_gpu_smoke")
            smoke(out, recipe, devices, fds)
            if validate_only:
                publish("validated")
                return
            if freeze_recipe(cfg, out) != recipe:
                raise RuntimeError("Sources changed during validation")
            timing_file = out / "budget.json"
            if not timing_file.exists():
                start = time.time()
                end = start + cfg["budget"]["max_hours"] * 3600
                train_end = end - cfg["budget"]["evaluation_reserve_minutes"] * 60
                write_json(timing_file, dict(start=start, train_deadline=train_end, deadline=end))
            timing = read(timing_file)
            training_end = timing["train_deadline"]
            end = timing["deadline"]
            evaluation = cfg["evaluation"]
            job = out / "learner"
            early_step = evaluation["early_checkpoint"]
            early = job / "checkpoints" / f"master_{early_step}.msgpack"
            details = dict(timing=timing, learner_progress=str(job / "progress.json"))
            early_eval = out / "evaluation" / f"dev_{early_step}"
            if not early.exists() and time.time() < training_end:
                publish("training", target=early_step, **details)
                train(out, job, devices, fds, deadline=training_end, stop_at=early_step)
            if early.is_file() and not (early_eval / "summary.json").exists() and time.time() < training_end:
                publish("evaluating_early_checkpoint", checkpoint=str(early), **details)
                evaluate(out, early, early_eval, devices[:1], fds[:1], evaluation["development_seed"],
                         evaluation["development_worlds"], evaluation["batch_size"],
                         evaluation["max_steps"], deadline=end)
            latest = read(job / "latest.json")
            if (time.time() < training_end and latest["steps"] < cfg["online"]["max_steps"]):
                publish("training", target=cfg["online"]["max_steps"], **details)
                last = train(out, job, devices, fds, deadline=training_end)
            else:
                last = job / "checkpoints" / f"master_{latest['label']}.msgpack"
            if not last.is_file():
                raise FileNotFoundError(last)
            saved = read(job / "latest.json")
            publish("evaluating", final_checkpoint=str(last), steps=saved["steps"], **details)
            jobs = [(last, out / "evaluation/final", evaluation["final_seed"], evaluation["final_worlds"])]
            for target in cfg["online"]["checkpoints"]:
                ckpt = job / "checkpoints" / f"master_{target}.msgpack"
                dest = out / "evaluation" / f"dev_{target}"
                if ckpt.exists() and not (dest / "summary.json").exists():
                    jobs.append((ckpt, dest, evaluation["development_seed"], evaluation["development_worlds"]))
            # A worker has exclusive use of one physical GPU for all its evaluation panels.
            def on_device(index):
                gpu = devices[index]
                for checkpoint, dest, seed, worlds in jobs[index::len(devices)]:
                    evaluate(out, checkpoint, dest, [gpu], [fd_by_gpu[gpu]], seed, worlds,
                             evaluation["batch_size"], evaluation["max_steps"], deadline=end)

            with ThreadPoolExecutor(max_workers=min(len(devices), len(jobs))) as pool:
                futures = [pool.submit(on_device, index) for index in range(min(len(devices), len(jobs)))]
                for future in futures:
                    future.result()
            summary = read(out / "evaluation/final/summary.json")
            publish("complete", steps=saved["steps"], final_checkpoint=str(last), timing=timing,
                    final_panel=summary["policies"], paired_all22=summary["paired"]["all_22"])
    except Exception as error:
        publish("failed", error=str(error))
        raise


def entry(args, cfg):
    out = (args.out or ROOT / "concept_mapping/runs" / cfg["name"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.queue_worker:
        inherited = int(os.environ["CRAFTAX_EPO_QUEUE_FD"])
        with os.fdopen(inherited, "a"):
            supervise(cfg, out)
        return
    with (out / "supervisor.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if read(out / "preset.json") != cfg:
                raise ValueError(f"A different study is active at {out}")
            print(f"Already active: {out}", flush=True)
            return
        prepare(cfg, out)
        if args.smoke:
            supervise(cfg, out, validate_only=True)
        elif args.queue or args.launch:
            if (out / "status.json").exists() and read(out / "status.json")["stage"] == "complete":
                print(f"Already complete: {out}", flush=True)
                return
            freeze_recipe(cfg, out)
            with (out / "supervisor.log").open("a") as log:
                command = [PYTHON, "-u", str(ROOT / "run_ppo_study.py"), "--config",
                           str(out / "preset.json"), "--out", str(out), "--queue-worker"]
                worker = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                          stderr=subprocess.STDOUT, start_new_session=True,
                                          pass_fds=(lock.fileno(),), env={**os.environ,
                                          "CRAFTAX_EPO_QUEUE_FD": str(lock.fileno())})
            write_json(out / "launch.json", dict(pid=worker.pid, at=utc(time.time()), command=command))
            print(f"Queued population supervisor {worker.pid}: {out}", flush=True)
        else:
            print(f"Prepared {out}", flush=True)
