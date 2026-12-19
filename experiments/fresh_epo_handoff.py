"""Retire the original paired supervisor while its checkpoint-bound children finish."""

import argparse
import ctypes
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import select
import signal
import time


ROOT = Path(__file__).resolve().parents[1]
PROC = Path("/proc")


def read(path):
    return json.loads(path.read_text())


def save(path, record):
    temp = path.with_suffix(".tmp")
    with temp.open("w") as stream:
        json.dump(record, stream, indent=2)
        stream.flush()
        os.fsync(stream.fileno())
    temp.replace(path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def proc_stat(proc):
    return (proc / "stat").read_text().rsplit(")", 1)[1].split()


def arguments(proc):
    return os.fsdecode((proc / "cmdline").read_bytes()).rstrip("\0").split("\0")


def opened(proc):
    paths = set()
    for fd in (proc / "fd").iterdir():
        try:
            paths.add(fd.readlink())
        except FileNotFoundError:
            pass
    return paths


def children(proc):
    result = set()
    for task in (proc / "task").iterdir():
        try:
            result.update((task / "children").read_text().split())
        except FileNotFoundError:
            continue
    return [PROC / pid for pid in sorted(result)]


def gpu_locks(devices):
    return {Path(f"/tmp/craftax-ppo-evaluation-gpu{gpu}.lock") for gpu in devices}


def open_pidfd(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    # The Darnassus conda Python was built with older headers. Linux x86-64
    # exposes pidfd_open as syscall 434 even when the Python binding is absent.
    if os.uname().machine != "x86_64":
        raise RuntimeError("Use a system Python with os.pidfd_open on this architecture")
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(434, ctypes.c_int(pid), ctypes.c_uint(0))
    if fd < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return fd


def inspect(study, handoff):
    launch = read(study / "launch.json")
    config = read(study / "realized.json")
    state = read(study / "status.json")
    pid = int(launch["pid"])
    proc = PROC / str(pid)
    stat = proc_stat(proc)
    args = arguments(proc)
    expected_tail = ["-u", str(ROOT / "run_ppo_study.py"), "--config", str(study / "preset.json"),
                     "--out", str(study), "--queue-worker"]
    # The launch timestamp is written just after Popen(), rounded to seconds.
    boot = next(int(line.split()[1]) for line in (PROC / "stat").read_text().splitlines()
                if line.startswith("btime "))
    started = boot + int(stat[19]) / os.sysconf("SC_CLK_TCK")
    devices = config["arms"]
    locks = gpu_locks(devices["epo"] + devices["ppo"]) | {study / "supervisor.lock"}
    if (args != launch["command"] or args[1:] != expected_tail or proc.stat().st_uid != os.getuid()
            or (proc / "cwd").resolve() != ROOT or int(stat[3]) != pid or int(stat[2]) != pid
            or abs(started - datetime.fromisoformat(launch["at"]).timestamp()) > 5
            or state["pid"] != pid or not locks <= opened(proc)):
        raise RuntimeError("The original supervisor identity or GPU locks do not match this study")
    training = state["stage"] == "training" and state.get("active_milestone") == handoff
    evaluating = state["stage"] == "development_evaluation" and state.get("steps") == handoff
    if not (training or evaluating):
        raise RuntimeError(f"Original supervisor has left the allowed {handoff}-step stage")
    complete = set()
    for arm in ("epo", "ppo"):
        manifest = read(study / arm / "latest.json")
        if manifest["steps"] > handoff:
            raise RuntimeError(f"{arm} has already advanced beyond the handoff")
        if manifest["steps"] == handoff:
            complete.add(arm)
    observed = {}
    for child in children(proc):
        try:
            cstat = proc_stat(child)
            if cstat[0] == "Z":
                continue
            cmd = arguments(child)
            fds = opened(child)
            if int(cstat[1]) != pid or cmd[:2] != args[:2] or (child / "cwd").resolve() != ROOT:
                raise RuntimeError(f"Unrecognized child of the old supervisor: {child.name}")
            if len(cmd) > 2 and cmd[2] == "train_fresh_epo.py":
                arm = cmd[cmd.index("--arm") + 1]
                tail = ["--config", str(study / "realized.json"), "--out", str(study / arm),
                        "--arm", arm, "--require-gpu", "--stop-at", str(handoff), "--deadline",
                        str(read(study / "budget.json")["train_deadline"])]
                if arm not in devices or cmd[3:] != tail:
                    raise RuntimeError("A trainer has an unexpected target or output path")
                needed = gpu_locks(devices[arm])
            elif len(cmd) > 2 and cmd[2] == "evaluate_fresh_epo.py" and evaluating:
                arm = "evaluation"
                def master(which):
                    return str(study / which / "checkpoints" / f"master_{handoff}.msgpack")
                ev = config["evaluation"]
                tail = ["--config", str(study / "realized.json"), "--control", master("ppo"),
                        "--evo", master("epo"), "--out", str(study / "evaluation" / f"dev_{handoff}"),
                        "--steps", str(handoff), "--worlds", str(ev["development_worlds"]),
                        "--seed", str(ev["development_seed"]), "--batch-size", str(ev["batch_size"]),
                        "--max-steps", str(ev["max_steps"])]
                if cmd[3:] != tail:
                    raise RuntimeError("Unexpected evaluation command during handoff")
                needed = gpu_locks(devices["epo"][:1])
            else:
                raise RuntimeError(f"Unexpected child at handoff: {child.name}")
            if arm in observed or not needed <= fds or study / "supervisor.lock" in fds:
                raise RuntimeError(f"Unexpected locks or duplicate child for {arm}")
            observed[arm] = {"pid": int(child.name), "start_ticks": int(cstat[19]), "command": cmd}
        except (FileNotFoundError, ProcessLookupError):
            continue
    if set(devices) - complete - observed.keys():
        raise RuntimeError("A trainer is absent before the handoff checkpoint has committed")
    return {"pid": pid, "start_ticks": int(stat[19]), "boot_id": (PROC / "sys/kernel/random/boot_id").read_text().strip(),
            "study": str(study), "handoff": handoff, "children": observed,
            "checkpointed": sorted(complete), "command": args, "stage": state["stage"]}


def handoff_probe(study, handoff):
    return inspect(Path(study).resolve(), handoff)


def retire_at_handoff(study, handoff):
    study = Path(study).resolve()
    path = study / "extension/handoff.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with (path.parent / "handoff.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = read(path) if path.exists() else None
        if record and (record["study"] != str(study) or record["handoff"] != handoff):
            raise RuntimeError("A different handoff was recorded at this location")
        if record and record["stage"] == "retired":
            return record
        if not record:
            snapshot = inspect(study, handoff)
            record = dict(snapshot, stage="intent", registered_at=time.time())
            save(path, record)
        pid = record["pid"]
        proc = PROC / str(pid)
        try:
            fd = open_pidfd(pid)
        except ProcessLookupError:
            fd = None
        if fd is not None:
            try:
                poll = select.poll()
                poll.register(fd, select.POLLIN)
                same_process = (not poll.poll(0)
                                and (PROC / "sys/kernel/random/boot_id").read_text().strip() == record["boot_id"]
                                and int(proc_stat(proc)[19]) == record["start_ticks"])
                if same_process:
                    # Freeze only the supervisor, so its children can continue but it cannot
                    # spawn the next training segment between validation and retirement.
                    inspect(study, handoff)
                    signal.pidfd_send_signal(fd, signal.SIGSTOP)
                    try:
                        end = time.monotonic() + 5
                        while not all(proc_stat(task)[0] == "T" for task in (proc / "task").iterdir()):
                            if time.monotonic() >= end:
                                raise TimeoutError("Original supervisor did not enter group stop")
                            time.sleep(.01)
                        verified = inspect(study, handoff)
                        record.update(children=verified["children"], checkpointed=verified["checkpointed"],
                                      prior_stage=verified["stage"], verified_at=time.time())
                        save(path, record)
                        signal.pidfd_send_signal(fd, signal.SIGTERM)
                    finally:
                        try:
                            signal.pidfd_send_signal(fd, signal.SIGCONT)
                        except ProcessLookupError:
                            pass
                    if not poll.poll(10000):
                        raise TimeoutError("Original supervisor still running after targeted SIGTERM")
            finally:
                os.close(fd)
        record.update(stage="retired", retired_at=time.time())
        save(path, record)
        return record


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Read-only probe of the live 500M handoff")
    cli.add_argument("--study", required=True, type=Path)
    cli.add_argument("--handoff", required=True, type=int)
    args = cli.parse_args()
    print(json.dumps(handoff_probe(args.study, args.handoff), indent=2))
