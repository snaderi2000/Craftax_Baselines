"""Foreground guardian for the original trajectory study and its inherited deadline."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from experiments.trajectory_concepts_report import ARMS, atomic, report
from run_reward_shaped_architectures import ROOT, PYTHON


def utc(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat(timespec="seconds")


def read(path, default=None):
    if default is not None and not path.exists():
        return default
    return json.loads(path.read_text())


def save(path, value):
    atomic(path, json.dumps(value, indent=2, allow_nan=False)+"\n")


def locked(path):
    if not path.is_file():
        return False
    with path.open("r") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        return False


def arguments(pid):
    folder = Path("/proc") / str(pid)
    try:
        if folder.stat().st_uid != os.getuid() or (folder/"stat").read_text().rsplit(")",1)[1].split()[0] in ("Z","X"):
            return []
        return [os.fsdecode(v) for v in (folder/"cmdline").read_bytes().split(b"\0") if v]
    except (OSError, IndexError):
        return []


def primary_supervisor(args, study):
    if "--queue-worker" not in args or str(ROOT/"run_ppo_study.py") not in args:
        return False
    try:
        return (Path(args[args.index("--out")+1]).resolve() == study
                and Path(args[args.index("--config")+1]).resolve() == study/"preset.json")
    except (IndexError,ValueError):
        return False


def outstanding_jobs(study):
    locks = [p for p in study.rglob(".lock") if p.relative_to(study).parts[0] not in ("watcher","followup")]
    found = [str(p.relative_to(study)) for p in locks if locked(p)]
    # The command-test program has no output lock, so also inspect exact child argv.
    modules = {"experiments.trajectory_concepts_"+n for n in ("commands","offline","ppo")}
    for directory in Path("/proc").iterdir():
        if not directory.name.isdigit():
            continue
        args = arguments(directory.name)
        if primary_supervisor(args, study):
            found.append("supervisor PID "+directory.name)
            continue
        try:
            module = args[args.index("-m")+1]
            destination = Path(args[args.index("--out")+1]).resolve()
        except (ValueError,IndexError):
            continue
        if module in modules and study in destination.parents and destination.relative_to(study).parts[0] != "followup":
            found.append(module+" PID "+directory.name)
    return found


def active_supervisor(study, state):
    pids = {state.get("pid"), read(study/"supervisor.json",{}).get("pid")}
    return locked(study/"supervisor.lock") or any(primary_supervisor(arguments(pid), study) for pid in pids if pid)


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# This is the one audited amendment to the registered primary workflow.
PPO_SOURCE = "experiments/trajectory_concepts_ppo.py"
ORIGINAL_PPO = "eab176c76418b7a0c2fb4e6ae3a7d0d290d687de759e497868498915ac673a13"
CORRECTED_PPO = "20d4f76e0c865eb1add5afe9089a638098e2856b83d2d469880ae92128f23c54"


def permitted_sources(study, launch):
    registered = launch["source_sha256"]
    current = {rel:checksum(ROOT/rel) for rel in registered}
    for rel, expected in registered.items():
        if checksum(study/"source"/Path(rel).name) != expected:
            raise ValueError(f"Original source snapshot changed: {rel}")
    if current == registered:
        return registered
    amended = {**registered, PPO_SOURCE:CORRECTED_PPO}
    if registered.get(PPO_SOURCE) != ORIGINAL_PPO or current != amended:
        raise ValueError("Live sources differ from both the original and timestamp-only correction")
    folder = study/"corrections/ppo_progress_timestamp"
    change = read(folder/"change.json")
    if (change["old_sha256"] != ORIGINAL_PPO or change["new_sha256"] != CORRECTED_PPO
            or change["launch_sha256"] != checksum(study/"launch.json")
            or checksum(folder/"trajectory_concepts_ppo.py") != CORRECTED_PPO):
        raise ValueError("Invalid timestamp correction ledger")
    original_validation = folder/"original_validation.json"
    if checksum(original_validation) != change["original_validation_sha256"]:
        raise ValueError("Original validation pointer changed")
    saved = read(original_validation)
    if not saved["passed"] or read(Path(saved["details"]))["sources"] != registered:
        raise ValueError("Original validation sources disagree with the launch")
    receipt = read(folder/"revalidation.json")
    expected_key = hashlib.sha256(json.dumps([amended,read(study/"preset.json")],sort_keys=True).encode()).hexdigest()
    validation = read(study/"validation.json")
    shared = study/"smoke"/expected_key/"passed.json"
    parent = folder/"parent_smoke/progress.json"
    if (validation["key"] != expected_key or Path(validation["details"]).resolve() != shared.resolve()
            or not validation["passed"] or not read(shared)["passed"] or read(shared)["sources"] != amended
            or receipt["shared_validation_sha256"] != checksum(shared)
            or receipt["parent_smoke_progress_sha256"] != checksum(parent)
            or read(parent).get("stage") != "complete"):
        raise ValueError("Corrected source has not passed shared and targeted parent validation")
    return amended


def recovery_checks(study, launch):
    expected_sources = permitted_sources(study, launch)
    if Path(launch["config"]).resolve() != study/"preset.json":
        raise ValueError("Launch references a different preset")
    off = study/"offline"
    if (off/"metrics.json").is_file():
        import numpy as np
        config = read(study/"preset.json")
        meta = read(off/"manifest.json")
        if (meta["args"]["seed"] != config["offline"]["seed"] or meta["args"]["epochs"] != config["offline"]["epochs"]
                or meta["args"]["max_worlds"] != 0 or meta["codes"] != 16 or meta["clip_length"] != 20):
            raise ValueError("Offline provenance disagrees with production preset")
        scores = read(off/"metrics.json")["worker_evaluation"]["test"]
        for name in ("true_code","shuffled_at_test","shuffled_training_control"):
            if not (0 <= scores[name]["accuracy"] <= 1 and np.isfinite(scores[name]["nll"])):
                raise ValueError("Incomplete offline evaluation")
        keys = ("worker.npz","control_worker.npz","encoder.npz","metrics.json","manifest.json")
        hashes = {name:checksum(off/name) for name in keys}
        if hashes[keys[0]] == hashes[keys[1]]:
            raise ValueError("Offline workers are identical")
        receipt = study/"watcher/offline_hashes.json"
        if receipt.exists() and hashes != read(receipt):
            raise ValueError("Offline artifacts changed since the guardian recorded them")
        save(receipt, hashes)
        flag = study/"offline_done.json"
        if not flag.exists():
            save(flag, {"finished":utc(time.time()),"recovered_from_complete_metrics":True})
    elif (study/"offline_done.json").exists() or any((off/n).exists() for n in ("worker.npz","control_worker.npz")):
        raise RuntimeError("Partially exported offline workers or missing immutable metrics; retaining original artifacts")
    validation = study/"validation.json"
    if validation.is_file():
        validated = read(validation)
        evidence = read(Path(validated["details"]))
        if not validated["passed"] or not evidence["passed"] or evidence["sources"] != expected_sources:
            raise ValueError("Existing validation differs from the registered source fingerprints")


def _final_metrics(study, cfg):
    budget, worlds = cfg["online"]["max_steps"], cfg["online"]["eval_worlds"]
    counts, missing = {}, []
    names = ["parent", *(f"{arm}_{seed}" for seed in cfg["seeds"] for arm in ARMS)]
    for name in names:
        target = 0 if name == "parent" else budget
        folder = study/name/"evaluation"/str(target)
        summary = read(folder/"summary.json", {})
        if summary.get("worlds") == worlds and (folder/"episodes.csv").is_file():
            counts[name] = {"wins":int(summary["all_22"]), "worlds":int(worlds), "steps":int(summary["actual_steps"])}
        else:
            missing.append(name)
    if not (study/"commands/command_effects.json").is_file():
        missing.append("command tests")
    if not (study/"offline_done.json").is_file():
        missing.append("offline discovery")
    if not (study/"validation.json").is_file():
        missing.append("source validation")
    return counts, missing


def finish(study, launch, status, why):
    cfg = read(study/"preset.json")
    try:
        report(study,cfg)
        report_error = None
    except Exception as exc:
        report_error = repr(exc)
    counts, missing = _final_metrics(study,cfg)
    curves = read(study/"learning_curves.json",{}) if not report_error else {}
    evidence = {"finished":utc(time.time()), "deadline":utc(launch["deadline"]), "reason":why,
                "result":"partial" if missing or report_error else "complete", "supervisor_stage":status.get("stage"),
                "job_errors":{k:v.get("error") for k,v in status.get("jobs",{}).items() if v.get("error")},
                "final_panels":counts, "missing":missing, "comparisons":curves.get("comparisons",{}),
                "report_error":report_error, "primary_report":str(study/"REPORT.md"),
                "followup_report":str(study/"followup/REPORT.md"), "followup_report_exists":(study/"followup/REPORT.md").exists()}
    text = ["# Primary trajectory experiment", "", f"**{evidence['result'].capitalize()}** at {evidence['finished']}. {why}", ""]
    for name, values in counts.items():
        text.append(f"- {name} completed all 22 achievements in {values['wins']:,}/{values['worlds']:,} worlds "
                    f"({values['wins']/values['worlds']:.2%}) after {values['steps']:,} new steps.")
    if missing:
        text.extend(["", "Outstanding at close: "+", ".join(missing)+"."])
    for k,v in evidence["job_errors"].items():
        text.append(f"- {k} reported {v}")
    if report_error:
        text.extend(["", f"Primary report generation encountered {report_error}."])
        if not (study/"REPORT.md").exists():
            atomic(study/"REPORT.md","\n".join(text)+"\n")
    correction = study/"corrections/ppo_progress_timestamp/revalidation.json"
    if correction.is_file():
        evidence["source_correction"] = str(correction)
        text.extend(["", "[Timestamp correction and CPU revalidation](corrections/ppo_progress_timestamp/revalidation.json)."])
    text.extend(["","[Primary report](REPORT.md)."])
    if evidence["followup_report_exists"]:
        text.append("[Follow-up report](followup/REPORT.md).")
    else:
        text.append("The follow-up report is expected at [followup/REPORT.md](followup/REPORT.md).")
    text.extend(["", "[Completion receipt](followup/primary_finished.json).",""])
    atomic(study/"COMPLETED.md","\n".join(text))
    save(study/"followup/primary_finished.json",evidence)
    return evidence


def reclaim(study, launch, state):
    retry = study/"watcher/recovery.json"
    if retry.exists():
        return "The single permitted recovery was already attempted."
    try:
        recovery_checks(study,launch)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        return f"Recovery could not use the original artifacts: {exc}."
    if time.time() >= launch["deadline"]:
        return "The original deadline elapsed before recovery."
    if active_supervisor(study,state) or outstanding_jobs(study):
        return None
    args = [PYTHON,"-u",str(ROOT/"run_ppo_study.py"),"--config",str(study/"preset.json"),
            "--out",str(study),"--queue-worker"]
    event = {"attempt":1,"started":utc(time.time()),"deadline":launch["deadline"],"argv":list(map(str,args))}
    # Persist the attempt before spawn so a watcher restart cannot launch twice.
    save(retry,event)
    try:
        with (study/"supervisor.log").open("a") as log:
            proc = subprocess.Popen(args,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL,start_new_session=True)
        event["pid"] = proc.pid
        save(retry,event)
        save(study/"supervisor.json", {"pid":proc.pid,"deadline":utc(launch["deadline"])})
        return None
    except OSError as exc:
        event["error"] = repr(exc)
        save(retry,event)
        return f"The recovery process could not start: {exc}."


def watch(study, interval):
    study = study.resolve()
    launch, cfg = read(study/"launch.json"), read(study/"preset.json")
    if cfg.get("study_type") != "trajectory_concepts":
        raise ValueError("Expected a registered trajectory concepts study")
    watch_dir = study/"watcher"
    watch_dir.mkdir(exist_ok=True)
    (study/"followup").mkdir(exist_ok=True)
    with (watch_dir/".lock").open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        lost_since = None
        while not (study/"followup/primary_finished.json").is_file():
            state = read(study/"status.json", {})
            now = time.time()
            active = active_supervisor(study,state)
            stage = state.get("stage","starting")
            why = None
            children = []
            if stage == "complete":
                why = "The primary supervisor marked the study complete."
            elif now >= launch["deadline"]:
                why = "The original eight-hour deadline has elapsed."
            elif active:
                lost_since = None
            else:
                children = outstanding_jobs(study)
                if children:
                    lost_since = None
                else:
                    lost_since = now if lost_since is None else lost_since
                    if now-lost_since >= min(30,interval):
                        _, missing = _final_metrics(study,cfg)
                        if not missing:
                            why = "All required evaluation and validation artifacts are present."
                        else:
                            why = reclaim(study,launch,state)
                            lost_since = None
            progress = {"pid":os.getpid(),"updated":utc(now),"stage":stage,"supervisor_active":active,
                        "deadline":utc(launch["deadline"]),"remaining_seconds":max(0,int(launch["deadline"]-now)),
                        "active_orphan_jobs":children, "jobs":state.get("jobs",{}),
                        "recovery":read(watch_dir/"recovery.json",{})}
            save(watch_dir/"progress.json", progress)
            if why:
                evidence = finish(study,launch,state,why)
                save(watch_dir/"progress.json",{**progress,"stage":evidence["result"],"reason":why})
                return
            time.sleep(max(0.1,min(interval,launch["deadline"]-time.time())))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",type=Path,required=True)
    parser.add_argument("--interval",type=float,default=30)
    args = parser.parse_args()
    if not 0 < args.interval <= 60:
        parser.error("Select a polling interval in (0, 60] seconds")
    watch(args.study,args.interval)
