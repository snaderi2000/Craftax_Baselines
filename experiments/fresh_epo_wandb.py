"""Backfill and follow the paired Craftax trainers in W&B, off the GPU processes."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from experiments.fresh_epo_wandb_metrics import evaluation_metrics, generation_metrics, training_metrics


def read(path):
    return json.loads(path.read_text())


def tracking_config(study):
    cfg = read(study / "realized.json")
    request_path = study / "extension" / "request.json"
    if not request_path.exists():
        return cfg, {"online": cfg["online"]}
    from experiments.fresh_epo_extension_config import prepare_extension

    request = read(request_path)
    expected = prepare_extension(study, request)
    effective_path = study / "extension" / "realized.json"
    extended = read(effective_path) if effective_path.exists() else expected
    if extended != expected:
        raise ValueError("W&B extension config disagrees with the requested schedule")
    old = cfg["online"]
    end_rate = old["learning_rate"] * old["learning_rate_final_fraction"]
    handoff = request["handoff_steps"]
    metadata = {
        "original_target_steps": old["max_steps"], "original_learning_rate": old["learning_rate"],
        "original_final_learning_rate": end_rate, "handoff_steps": handoff,
        "handoff_learning_rate": old["learning_rate"] + (end_rate - old["learning_rate"]) * handoff / old["max_steps"],
        "requested_target_steps": request["fixed_target_steps"],
        "aligned_target_steps": extended["online"]["max_steps"],
        "checkpoint_interval": request["checkpoint_interval"],
    }
    return extended, {"online": extended["online"], "schedule_extension": metadata}


def run_identity(study, cfg, arm, entity, project):
    start = int(read(study / "budget.json")["start"])
    group = f"{cfg['name']}-{start}"
    return group, hashlib.sha256(f"{entity}/{project}/{group}/{arm}".encode()).hexdigest()[:12]


def update_existing_configs(study, entity, project, api):
    from wandb_gql import gql

    cfg, fields = tracking_config(study)
    if "schedule_extension" not in fields:
        raise ValueError("No published extension request")
    # SDK Run.update also calls summary.update(), which can overwrite live metrics.
    # This public GraphQL mutation only touches the run configuration.
    mutation = gql("""mutation ExtensionConfig($id: String!, $name: String!, $entity: String!,
                                               $project: String!, $config: JSONString!) {
        upsertBucket(input: {id: $id, name: $name, entityName: $entity, modelName: $project, config: $config}) {
            bucket { id config }
        }
    }""")
    for arm in ("epo", "ppo"):
        group, rid = run_identity(study, cfg, arm, entity, project)
        path = f"{entity}/{project}/{rid}"
        run = api.run(path)
        if run.group != group or run.config.get("arm") != arm or run.config.get("seed") != cfg["seed"]:
            raise ValueError(f"Unexpected run identity at {path}")
        if any(run.config.get(k) != v for k, v in fields.items()):
            payload = json.loads(run.json_config)
            payload.update({k: {"value": v, "desc": None} for k, v in fields.items()})
            variables = {"id": run.storage_id, "name": rid, "entity": entity, "project": project,
                         "config": json.dumps(payload)}
            response = api.client.execute(mutation, variable_values=variables)["upsertBucket"]["bucket"]
            if response["id"] != run.storage_id:
                raise RuntimeError(f"W&B returned a different run for {path}")
            returned = response.get("config") or {}
            if isinstance(returned, str):
                returned = json.loads(returned)
            returned_target = returned.get("online", {}).get("value", {}).get("max_steps")
            print(f"{arm} W&B mutation returned target {returned_target}", flush=True)
        deadline = time.monotonic() + 120
        while True:
            api.flush()
            fresh = api.run(path)
            if all(fresh.config.get(k) == v for k, v in fields.items()):
                break
            if time.monotonic() >= deadline:
                raise RuntimeError(f"W&B readback still shows target {fresh.config.get('online', {}).get('max_steps')} "
                                   f"for {path}")
            time.sleep(5)
        print(f"{arm} verified target {fields['online']['max_steps']} at {fresh.url}", flush=True)


def status(directory, **fields):
    path = directory / "status.tmp"
    path.write_text(json.dumps(fields, indent=2))
    path.replace(directory / "status.json")


def new_records(study, arm, stream, known):
    batch = []
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line.endswith(b"\n"):
            stream.seek(offset)
            break
        if line.startswith(b"{"):
            row = json.loads(line)
            metrics = training_metrics(row)
            if metrics:
                batch.append((f"training/{row['steps']}", metrics))
    if arm == "epo":
        for path in sorted((study / arm).glob("generation_*.json")):
            if path.stem not in known:
                batch.append((path.stem, generation_metrics(read(path))))
    for path in (study / "evaluation").glob("*/summary.json"):
        label = path.parent.name
        if label not in known and (label == "final" or label.startswith("dev_")):
            batch.append((label, evaluation_metrics(read(path), arm, label.split("_")[0])))
    return sorted(batch, key=lambda event: event[1]["env_steps"])


def follow(study, arm, entity, project, directory):
    import wandb

    cfg, schedule = tracking_config(study)
    group, run_id = run_identity(study, cfg, arm, entity, project)
    init = read(study / arm / "initialization.json")
    url = f"https://wandb.ai/{entity}/{project}/runs/{run_id}"
    status(directory, stage="connecting", url=url, pid=os.getpid())
    with sqlite3.connect(directory / "history.sqlite") as db:
        db.execute("CREATE TABLE IF NOT EXISTS history (event TEXT UNIQUE, metrics TEXT NOT NULL)")
        known = {event for event, in db.execute("SELECT event FROM history")}
        run = wandb.init(entity=entity, project=project, id=run_id, resume="allow", group=group,
                         name=f"{cfg['name']}-{arm}-seed{cfg['seed']}", job_type=arm, mode="online",
                         dir=str(directory), config={
                             "arm": arm, "seed": cfg["seed"], "evolution_enabled": arm == "epo",
                             "gpu_count": len(cfg["arms"][arm]), **schedule,
                             "evaluation": cfg["evaluation"], "parameters": init["total_parameters"],
                         }, settings=wandb.Settings(console="off", disable_git=True, disable_code=True,
                                                    save_code=False, x_disable_stats=True, init_timeout=35))
        if "schedule_extension" in schedule:
            # A resumed run can keep the first invocation's config even if init received a new one.
            run.config.update(schedule, allow_val_change=True)
        run.define_metric("env_steps", summary="max")
        run.define_metric("*", step_metric="env_steps", step_sync=False)
        # The SDK's resumed step is the next history index. A durable insertion order
        # makes this index stable even when delayed evaluations refer to earlier steps.
        next_step = run.step
        with (study / arm / "training.log").open("rb") as stream:
            while True:
                stage = read(study / "status.json")["stage"]
                for key, metrics in new_records(study, arm, stream, known):
                    if key not in known:
                        db.execute("INSERT INTO history VALUES (?, ?)", (key, json.dumps(metrics)))
                        known.add(key)
                db.commit()
                for rowid, metrics in db.execute(
                    "SELECT rowid, metrics FROM history WHERE rowid > ? ORDER BY rowid", (next_step,)
                ):
                    run.log(json.loads(metrics), step=rowid - 1)
                    next_step = rowid
                status(directory, stage="following", events=next_step, url=run.url, pid=os.getpid())
                if stage in {"complete", "failed"}:
                    run.finish(exit_code=int(stage == "failed"))
                    status(directory, stage=stage, events=next_step, url=url)
                    return
                time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", required=True, type=Path)
    parser.add_argument("--entity", required=True)
    parser.add_argument("--project", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--arm", choices=("epo", "ppo"), help="Run a single foreground worker")
    mode.add_argument("--update-config", action="store_true", help="Update only the two existing W&B run configs")
    args = parser.parse_args()
    study = args.study.resolve()
    os.environ.update(CUDA_VISIBLE_DEVICES="", WANDB_MODE="online", WANDB_DISABLE_GIT="true")
    if args.update_config:
        import wandb

        update_existing_configs(study, args.entity, args.project, wandb.Api(timeout=20))
        return
    for arm in ([args.arm] if args.arm else ["epo", "ppo"]):
        directory = study / "wandb_tracking" / arm
        directory.mkdir(parents=True, exist_ok=True)
        if not args.arm:
            with (directory / "worker.log").open("a") as log:
                subprocess.Popen([sys.executable, "-u", "-m", "experiments.fresh_epo_wandb",
                                  "--study", str(study), "--entity", args.entity, "--project",
                                  args.project, "--arm", arm], stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            continue
        with (directory / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return
            while True:
                try:
                    follow(study, arm, args.entity, args.project, directory)
                    return
                except Exception as exc:
                    print(f"Tracker error ({type(exc).__name__}): {exc}", flush=True)
                    status(directory, stage="retrying", error=type(exc).__name__, pid=os.getpid())
                    time.sleep(60)


if __name__ == "__main__":
    main()
