"""Validate a schedule extension and hand its existing runtime state to the unchanged trainer."""

import hashlib
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SCHEDULE_KEYS = {"learning_rate", "learning_rate_final_fraction", "max_steps", "checkpoints"}


def _read(path):
    return json.loads(path.read_text())


def _write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def _align(value, batch):
    return ((value + batch - 1) // batch) * batch


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _signature(config):
    return _sha(json.dumps({k: v for k, v in config.items() if k != "signature"},
                          sort_keys=True).encode())


def _new_schedule(old, handoff, target, interval):
    batch = old["num_envs"] * old["num_steps"]
    if min(interval, handoff) <= 0 or not handoff < old["max_steps"] < target:
        raise ValueError("Expected a future target and a handoff before the old schedule ends")
    if handoff % batch or handoff not in old["checkpoints"] or target % batch:
        raise ValueError("Handoff and target must be full updates, and handoff a scheduled save")
    end_rate = old["learning_rate"] * old["learning_rate_final_fraction"]
    old_end = _align(old["max_steps"], batch)
    join_rate = old["learning_rate"] + (end_rate - old["learning_rate"]) * handoff / old_end
    # The restored Optax schedule counter is absolute. Extrapolating to step zero makes
    # its new straight line connect the rate at handoff to the same final rate at target.
    intercept = join_rate + (join_rate - end_rate) * handoff / (target - handoff)
    saves = {step for step in old["checkpoints"] if step <= handoff}
    saves.update(_align(step, batch) for step in range(interval, target, interval) if step > handoff)
    return dict(max_steps=target, checkpoints=sorted(saves | {target}), learning_rate=intercept,
                learning_rate_final_fraction=end_rate / intercept)


def prepare_extension(study, request):
    """Return the extended realized config without changing any files."""
    source = _read(Path(study) / "realized.json")
    old = source["online"]
    batch = old["num_envs"] * old["num_steps"]
    target = request["fixed_target_steps"]
    interval = request["checkpoint_interval"]
    if type(target) is not int or type(interval) is not int:
        raise ValueError("Target and checkpoint interval must be integer steps")
    handoff = _align(source["evaluation"]["early_checkpoint"], batch)
    schedule = _new_schedule(old, handoff, _align(target, batch), interval)
    return {**source, "online": {**old, **schedule}}


def _inspect_restart(runtime_path, master_hash, arm_config, step):
    import msgpack

    blob = runtime_path.read_bytes()
    runtime_hash = _sha(blob)
    state = msgpack.unpackb(blob, raw=False)
    if set(state) != {"0", "1", "2", "3", "4"}:
        raise ValueError("Missing components in serialized trainer restart")
    if _sha(msgpack.packb(state["0"], use_bin_type=True)) != master_hash:
        raise ValueError("Runtime policy weights differ from the verified master checkpoint")
    cfg = arm_config["settings"]
    stream_keys = {"obs", "world", "hidden", "reset", "key", "gene", "version", "cohort"}
    if cfg.get("observation_gene"):
        stream_keys.update(("master_hidden", "latest_score"))
    if set(state["2"]) != stream_keys:
        raise ValueError("Missing environment, recurrent, PRNG or cohort state")
    expected = step // (cfg["num_steps"] * cfg["num_envs"]) * cfg["update_epochs"] * cfg["minibatches"]
    adam, schedule = (state["1"]["1"][k] for k in ("0", "1"))
    for count in (adam["count"], schedule["count"]):
        shape, dtype, data = msgpack.unpackb(count.data, raw=False)
        if shape or dtype != "int32" or int.from_bytes(data, sys.byteorder, signed=True) != expected:
            raise ValueError("Adam or learning-rate counter differs from the checkpoint step")
    for k, shape in (("3", [1 + cfg["population_size"], cfg["gene_dim"]]),
                     ("4", [3, 1 + cfg["population_size"]])):
        if msgpack.unpackb(state[k].data, raw=False)[0] != shape:
            raise ValueError("Population bank or generation totals have an incompatible shape")
    return runtime_hash


def stage_completed_study(source, destination, extended):
    """Copy the final paired runtime by hard link and set a constant continuation rate."""
    original = _read(source / "realized.json")
    old, new = original["online"], extended["online"]
    handoff = old["max_steps"]
    if not (source / "status.json").is_file() or _read(source / "status.json")["stage"] != "complete":
        raise ValueError("Continuation requires a completed source study")
    if (old.keys() != new.keys() or any(old[k] != new[k] for k in old.keys() - SCHEDULE_KEYS)
            or new["learning_rate_final_fraction"] != 1.
            or new["learning_rate"] != old["learning_rate"] * old["learning_rate_final_fraction"]):
        raise ValueError("Continuation must hold the prior final rate and retain the trainer settings")
    trainer_hash = _sha((ROOT / "train_fresh_epo.py").read_bytes())
    records = {}
    for arm in ("epo", "ppo"):
        origin = source / arm
        parent, saved = (_read(origin / name) for name in ("configuration.json", "latest.json"))
        if (parent["signature"] != _signature(parent) or parent["recipe_sha256"] != trainer_hash
                or parent["arm"] != arm or parent["smoke"] or parent["seed"] != extended["seed"]
                or parent["devices"] != len(extended["arms"][arm])
                or any(parent["settings"].get(k) != v for k, v in old.items())):
            raise ValueError(f"Source trainer settings differ for {arm}")
        if (saved["stage"] != "complete" or saved["steps"] != handoff or saved["label"] != handoff
                or saved["signature"] != parent["signature"] or saved["arm"] != arm):
            raise ValueError(f"Source endpoint differs for {arm}")
        weights = origin / saved["master"]
        runtime = origin / saved["restart"]
        if _sha(weights.read_bytes()) != saved["sha256"]:
            raise ValueError(f"Source policy hash differs for {arm}")
        runtime_hash = _inspect_restart(runtime, saved["sha256"], parent, handoff)
        configured = {**parent, "settings": {**parent["settings"], **new}}
        configured["signature"] = _signature(configured)
        folder = destination / arm
        latest = folder / "latest.json"
        if not latest.exists():
            (folder / "checkpoints").mkdir(parents=True, exist_ok=True)
            for file in (weights, weights.with_suffix(".json"), runtime, origin / "founder.json",
                         origin / "initialization.json"):
                link = folder / file.relative_to(origin)
                if not link.exists():
                    os.link(file, link)
                elif not os.path.samefile(file, link):
                    raise ValueError(f"An unrelated file occupies {link}")
            _write(folder / "configuration.json", configured)
            _write(latest, {**saved, "signature": configured["signature"]})
        if (_read(folder / "configuration.json") != configured
                or _read(latest)["signature"] != configured["signature"] or _read(latest)["steps"] < handoff):
            raise ValueError(f"Continuation files disagree for {arm}")
        records[arm] = dict(steps=handoff, generation=saved["generation"], policy_sha256=saved["sha256"],
                            runtime_sha256=runtime_hash)
    return records


def migrate_arm(study, arm, source_realized, extended, handoff):
    """Under the supervisor lock, archive the handoff and change only its two resume manifests.

    Returns the verification record. Safe to repeat after a partial update or later checkpoint.
    """
    study = Path(study)
    folder = study / arm
    if arm not in ("epo", "ppo") or source_realized.keys() != extended.keys():
        raise ValueError("Unexpected arm or config structure")
    old, new = source_realized["online"], extended["online"]
    if (any(source_realized[k] != extended[k] for k in source_realized if k != "online")
            or old.keys() != new.keys()
            or any(old[k] != new[k] for k in old.keys() - SCHEDULE_KEYS)):
        raise ValueError("Only learning-rate endpoints and training/save horizons may change")
    batch = old["num_envs"] * old["num_steps"]
    if (handoff != _align(source_realized["evaluation"]["early_checkpoint"], batch)
            or handoff not in old["checkpoints"] or new["max_steps"] <= old["max_steps"]
            or new["max_steps"] % batch or new["checkpoints"] != sorted(set(new["checkpoints"]))
            or handoff not in new["checkpoints"] or new["checkpoints"][-1] != new["max_steps"]
            or any(s <= 0 or s % batch for s in new["checkpoints"])):
        raise ValueError("Extended checkpoint schedule disagrees with the handoff")
    from math import isclose

    for fraction, label in ((handoff, "handoff"), (None, "terminal")):
        def rate(cfg):
            f = 1 if fraction is None else fraction / _align(cfg["max_steps"], batch)
            return cfg["learning_rate"] * (1 + f * (cfg["learning_rate_final_fraction"] - 1))
        if not isclose(rate(old), rate(new), rel_tol=1e-12):
            raise ValueError(f"Learning rate disagrees at {label}")

    archive = folder / "extension_handoff" / str(handoff)
    record_path = archive / "verified.json"
    cfg_path, latest_path = folder / "configuration.json", folder / "latest.json"
    live_cfg, live_latest = _read(cfg_path), _read(latest_path)
    trained = _sha((ROOT / "train_fresh_epo.py").read_bytes())
    if _read(study / "recipe.json")["sources"]["train_fresh_epo.py"] != trained:
        raise ValueError("Trainer source differs from the validated study recipe")
    if record_path.exists():
        record = _read(record_path)
        parent, saved = record["configuration"], record["latest"]
    else:
        parent, saved = live_cfg, live_latest
    if (parent["signature"] != _signature(parent) or parent["recipe_sha256"] != trained
            or parent["arm"] != arm or parent["smoke"] or parent["seed"] != source_realized["seed"]
            or parent["devices"] != len(source_realized["arms"][arm])
            or any(parent["settings"].get(k) != v for k, v in old.items())):
        raise ValueError(f"Parent trainer settings or signature mismatch for {arm}")
    if (saved["arm"] != arm or saved["signature"] != parent["signature"]
            or saved["label"] != handoff or saved["steps"] != handoff
            or saved["master"] != f"checkpoints/master_{handoff}.msgpack"
            or saved["restart"] not in ("restart_a.msgpack", "restart_b.msgpack")):
        raise ValueError(f"Expected {arm}'s complete handoff manifest at {handoff}")
    sidecar = _read((folder / saved["master"]).with_suffix(".json"))
    if any(saved.get(k) != v for k, v in sidecar.items()) or sidecar["sha256"] != _sha((folder / saved["master"]).read_bytes()):
        raise ValueError("Original inference checkpoint failed its integrity check")
    desired = {**parent, "settings": {**parent["settings"], **new}}
    desired["signature"] = _signature(desired)
    adopted = {**saved, "signature": desired["signature"]}
    if live_cfg not in (parent, desired):
        raise ValueError("The active trainer configuration changed independently")
    advanced = live_latest["steps"] > handoff and live_latest["signature"] == desired["signature"]
    if live_latest not in (saved, adopted) and not (advanced and record_path.exists() and live_cfg == desired):
        raise ValueError("The live checkpoint moved during adoption")
    archive.mkdir(parents=True, exist_ok=True)
    immutable = archive / saved["restart"]
    if not immutable.exists():
        if record_path.exists():
            raise ValueError("Archived runtime is missing")
        os.link(folder / saved["restart"], immutable)
    runtime_hash = _inspect_restart(immutable, saved["sha256"], parent, handoff)
    if not advanced and not os.path.samefile(immutable, folder / saved["restart"]):
        if _sha((folder / saved["restart"]).read_bytes()) != runtime_hash:
            raise ValueError("Live runtime differs from the handoff")
    verification = dict(configuration=parent, latest=saved, runtime_sha256=runtime_hash,
                        extended_signature=desired["signature"])
    if record_path.exists() and verification != record:
        raise ValueError("Archived handoff differs from this extension")
    if not record_path.exists():
        _write(record_path, verification)
    if live_cfg != desired:
        _write(cfg_path, desired)
    if not advanced and live_latest != adopted:
        _write(latest_path, adopted)
    return verification
