"""Stop the selected memory-study trainers using their verified 100M restart checkpoint."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import select
import signal
import time


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "concept_mapping/runs/trail_gtrxl_memory_1b"
RECEIPTS = STUDY / "cutover_100m"
TARGET = 100_000_000
ACTUAL = 100_007_936


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    tmp = path.with_suffix(".pending.json")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": h.hexdigest()}


def identity(name, gpu):
    job = STUDY / name
    run = read(STUDY / "status.json")["jobs"][name]
    pid = int(run["pid"])
    progress = read(job / "progress.json")
    proc = Path("/proc") / str(pid)
    args = proc.joinpath("cmdline").read_bytes().decode().rstrip("\0").split("\0")
    arm, seed = name.rsplit("_", 1)
    expected = ["-m", "experiments.gtrxl_ppo", "--config", str(STUDY / "preset.json"),
                "--arm", arm, "--seed", seed,
                "--out", str(job), "--require-gpu"]
    trainer_lock = Path(f"/tmp/craftax-ppo-evaluation-gpu{gpu}.lock")
    locks = [f.readlink() for f in (proc / "fd").iterdir() if f.exists()]
    if (proc.stat().st_uid != os.getuid() or run["state"] != "running"
            or run["gpu"] != gpu or progress["pid"] != pid
            or proc.joinpath("cwd").resolve() != ROOT or args[args.index("-m"):] != expected
            or trainer_lock not in locks):
        raise RuntimeError(f"Unexpected trainer identity for {name} (PID {pid})")
    return pid, proc.joinpath("stat").read_text().rsplit(")", 1)[1].split()[19], args


def stop_if_ready(name, gpu):
    job = STUDY / name
    receipt = RECEIPTS / f"{name}.json"
    record = read(receipt)
    if record["stage"] == "stopped":
        return True
    evaluation = job / "evaluation" / str(TARGET)
    if not (evaluation / "summary.json").is_file():
        return False
    summary = read(evaluation / "summary.json")
    latest = read(job / "latest.json")
    if not (summary["actual_steps"] == latest["steps"] == ACTUAL
            and summary["worlds"] == summary["terminal"] == 512
            and latest["label"] == str(TARGET) and latest["phase"] == "ppo"
            and latest["signature"] == read(job / "configuration.json")["signature"]):
        raise RuntimeError(f"Unexpected 100M checkpoint or evaluation for {name}")
    with (evaluation / "episodes.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if (len(rows) != 512 or len({r["world_seed"] for r in rows}) != 512 or
            not all(int(r["terminal"]) for r in rows) or
            sum(int(r["all_22"]) for r in rows) != summary["all_22"]):
        raise RuntimeError(f"Incomplete 100M evaluation for {name}")
    pidfd = os.pidfd_open(record["pid"])
    try:
        pid, start, args = identity(name, gpu)
        if (pid, start) != (record["pid"], record["start_ticks"]):
            raise RuntimeError(f"Trainer PID changed for {name}")
        core = job / "checkpoints" / f"core_{TARGET}.msgpack"
        restart = job / latest["restart"]
        if min(core.stat().st_size, restart.stat().st_size) <= 0:
            raise ValueError(f"Empty checkpoint for {name}")
        record.update(stage="stopping", manifest=latest, core=digest(core),
                      restart=digest(restart), evaluation=str(evaluation),
                      worlds=512, all_22=summary["all_22"],
                      last_progress=read(job / "progress.json"), command=args,
                      requested_signal="SIGTERM", requested_at=time.time())
        save(receipt, record)
        signal.pidfd_send_signal(pidfd, signal.SIGTERM)
        poll = select.poll()
        poll.register(pidfd, select.POLLIN)
        if not poll.poll(30000):
            raise TimeoutError(f"Trainer {pid} still alive after SIGTERM")
    finally:
        os.close(pidfd)
    stopped = time.time()
    last_progress = read(job / "progress.json")
    record.update(stage="stopped", exited_at=stopped, last_progress=last_progress)
    save(job / "progress.json", {**last_progress, "stage": "intentionally stopped at 100M",
                                "steps": ACTUAL, "last_observed_steps": last_progress["steps"],
                                "updated": stopped, "stop_receipt": str(receipt)})
    save(receipt, record)
    print(f"{name} stopped at durable step {ACTUAL}; all-22 = {summary['all_22']}/512", flush=True)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--remaining-for-epo", action="store_true",
                        help="Switch the four single-GPU jobs to EPO from their saved 100M checkpoints.")
    args = parser.parse_args()
    RECEIPTS.mkdir(exist_ok=True)
    jobs = ({"gtrxl_81": 0, "gtrxl_82": 1, "sru_81": 2, "sru_82": 3}
            if args.remaining_for_epo else {"fresh_sru_81": 4, "fresh_sru_82": 5})
    with (RECEIPTS / "worker.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name, gpu in jobs.items():
            path = RECEIPTS / f"{name}.json"
            if not path.is_file():
                pid, start, args = identity(name, gpu)
                save(path, dict(stage="waiting_for_100m_evaluation", job=name, gpu=gpu,
                                pid=pid, start_ticks=start, command=args, registered_at=time.time()))
        while jobs:
            for name, gpu in list(jobs.items()):
                if stop_if_ready(name, gpu):
                    del jobs[name]
            if jobs:
                time.sleep(3)


if __name__ == "__main__":
    main()
