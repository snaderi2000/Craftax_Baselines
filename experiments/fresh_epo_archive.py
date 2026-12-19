"""Keep the trainer's rotating full restart at each requested checkpoint."""

import errno
import hashlib
import json
import os
from pathlib import Path
import tempfile

import msgpack


def _read(path):
    return json.loads(path.read_bytes())


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _stream_sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _validate_metadata(archive, arm, step):
    saved = _read(archive / "latest.json")
    master = f"checkpoints/master_{step}.msgpack"
    if (saved["arm"] != arm or saved["steps"] != step or saved["label"] != step
            or saved["master"] != master or saved["restart"] not in ("restart_a.msgpack", "restart_b.msgpack")):
        raise ValueError(f"Wrong checkpoint identity in {archive}")
    sidecar = _read((archive / master).with_suffix(".json"))
    if any(sidecar[key] != saved[key] for key in ("arm", "steps", "label", "sha256", "master",
                                                  "generation", "gene_dim", "signature")):
        raise ValueError(f"Policy metadata disagrees with restart manifest in {archive}")
    config = _read(archive / "configuration.json")
    if config["arm"] != arm or config["signature"] != saved["signature"]:
        raise ValueError(f"Training configuration disagrees with restart manifest in {archive}")
    return saved


def _restart_digest(archive, saved):
    """Verify the embedded weights and all five Flax tuple fields without JAX."""
    master = archive / saved["master"]
    with master.open("rb") as policy_file:
        if _stream_sha256(policy_file) != saved["sha256"]:
            raise ValueError(f"Policy SHA-256 mismatch in {archive}")
    restart = archive / saved["restart"]
    with restart.open("rb") as stream:
        unpacker = msgpack.Unpacker(stream, raw=False)
        if unpacker.read_map_header() != 5 or unpacker.unpack() != "0":
            raise ValueError(f"Invalid full restart tuple in {archive}")
        start = unpacker.tell()
        unpacker.skip()
        size = unpacker.tell() - start
        if size != master.stat().st_size:
            raise ValueError(f"Embedded policy size mismatch in {archive}")
        for key in ("1", "2", "3", "4"):
            if unpacker.unpack() != key:
                raise ValueError(f"Missing full restart field {key} in {archive}")
            unpacker.skip()
        if unpacker.tell() != restart.stat().st_size:
            raise ValueError(f"Trailing bytes in full restart in {archive}")
        stream.seek(start)
        if hashlib.sha256(stream.read(size)).hexdigest() != saved["sha256"]:
            raise ValueError(f"Full restart belongs to a different policy in {archive}")
        stream.seek(0)
        return _stream_sha256(stream)


def archive_latest(study, arm, milestones):
    """Publish the current milestone atomically. Returns its step, otherwise None."""
    src = Path(study) / arm
    manifest = src / "latest.json"
    if not manifest.exists():
        return None
    saved = _read(manifest)
    step = saved["steps"]
    if step not in milestones:
        return None
    root = src / "full_checkpoints"
    dest = root / str(step)
    if dest.is_dir():
        _verify_archive(dest, arm, step, deep=False)
        if _read(dest / "latest.json")["sha256"] != saved["sha256"]:
            raise ValueError(f"Existing archive is for different weights at {step}")
        return step
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root, prefix=f".{step}-") as staging:
        # TemporaryDirectory owns its wrapper. Only its completed inner directory moves.
        tmp = Path(staging) / "checkpoint"
        (tmp / "checkpoints").mkdir(parents=True)
        os.link(manifest, tmp / "latest.json")
        if _read(tmp / "latest.json") != saved:
            return None
        if (saved["master"] != f"checkpoints/master_{step}.msgpack" or
                saved["restart"] not in ("restart_a.msgpack", "restart_b.msgpack")):
            raise ValueError(f"Unexpected file names in {manifest}")
        policy = Path(saved["master"])
        for path in (policy, policy.with_suffix(".json"), Path(saved["restart"]), Path("configuration.json")):
            os.link(src / path, tmp / path)
        # The writer alternates slots, replacing each file before publishing latest.json.
        # Pinned inodes remain valid through future saves, even if they happen mid-hash.
        if _read(manifest) != saved:
            return None
        _validate_metadata(tmp, arm, step)
        restart_hash = _restart_digest(tmp, saved)
        (tmp / "integrity.json").write_text(json.dumps({
            "restart_sha256": restart_hash, "restart_bytes": (tmp / saved["restart"]).stat().st_size,
            "policy_bytes": (tmp / policy).stat().st_size,
        }) + "\n")
        for path in tmp.rglob("*"):
            if path.is_file():
                _sync(path)
        _sync(tmp / "checkpoints")
        _sync(tmp)
        try:
            tmp.rename(dest)
        except OSError as exc:
            if exc.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
            _verify_archive(dest, arm, step, deep=False)
            if _read(dest / "integrity.json")["restart_sha256"] != restart_hash:
                raise ValueError(f"Competing checkpoint archives disagree at {step}") from exc
        _sync(root)
        _sync(src)
    return step


def _verify_archive(directory, arm, step, deep):
    saved = _validate_metadata(directory, arm, step)
    integrity = _read(directory / "integrity.json")
    if ((directory / saved["restart"]).stat().st_size != integrity["restart_bytes"] or
            (directory / saved["master"]).stat().st_size != integrity["policy_bytes"]):
        raise ValueError(f"File size mismatch in {directory}")
    if deep and _restart_digest(directory, saved) != integrity["restart_sha256"]:
        raise ValueError(f"Full restart SHA-256 mismatch in {directory}")


def verify_archives(study, arm, milestones, *, deep=False):
    """Require every supplied milestone, optionally rehashing all policy and restart bytes."""
    steps = sorted(set(milestones))
    root = Path(study) / arm / "full_checkpoints"
    for step in steps:
        _verify_archive(root / str(step), arm, step, deep)
    return steps
