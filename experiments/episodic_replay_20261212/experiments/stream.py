"""Checksummed, chronological native replay with a fixed model fork point.

The first eight lanes are development data. Keep them in their original
positions so the lane IDs used by the event encoder remain stable. Consumers
must use only lanes 8 onward as training data.
"""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from flax import serialization
import jax
import numpy as np

from experiments import event_features
from models.clean_search import ACTIONS, CELLS, CONTEXT, MOB_BITS, PLAYER_SIZE, TILES


DEV_LANES = tuple(range(8))
_FRAMES = {"terrain": (CELLS, np.uint8), "mob": (CELLS, np.uint8),
           "player": (PLAYER_SIZE, np.float32)}
_FIELDS = {"action", "reward", "done", *_FRAMES, *("root_" + k for k in _FRAMES)}
_FROZEN = ("policy.msgpack", "model.msgpack", "encoder.npz")


def _name(index):
    return f"block-{index:06d}.npz"


def _shape(block):
    if set(block) != _FIELDS or block["action"].ndim != 2:
        raise ValueError("Expected only the nine native factual fields with [time,lane] actions")
    shape = block["action"].shape
    if (not shape[0] or block["action"].dtype.kind not in "iu"
            or block["done"].shape != shape or block["done"].dtype != np.bool_
            or block["reward"].shape != shape or block["reward"].dtype != np.float32):
        raise ValueError("Invalid factual action, reward or done shape/dtype")
    for field, (width, dtype) in _FRAMES.items():
        root, target = block["root_" + field], block[field]
        if (root.shape != (*shape, CONTEXT, width) or target.shape != (*shape, width)
                or root.dtype != dtype or target.dtype != dtype):
            raise ValueError(f"Invalid native {field} shape/dtype")
    return shape


def _validate(block, previous):
    """Verify packed values and the entire four-frame history, including seams."""
    if (np.any(block["action"] < 0) or np.any(block["action"] >= ACTIONS)
            or not np.isfinite(block["reward"]).all()):
        raise ValueError("Invalid action or reward")
    for prefix in ("root_", ""):
        if (np.any(block[prefix + "terrain"] >= TILES)
                or np.any(block[prefix + "mob"] >= (1 << MOB_BITS))
                or not np.isfinite(block[prefix + "player"]).all()):
            raise ValueError("Invalid native observations")

    def check(before, after):
        reset = before["done"][..., None, None]
        for field in _FRAMES:
            root = "root_" + field
            shifted = np.concatenate((before[root][..., 1:, :], before[field][..., None, :]), axis=2)
            # The terminal successor is saved as observed. The next action sees
            # four copies of the independently reset world's first observation.
            expected = np.where(reset, after[root][..., -1:, :], shifted)
            if not np.array_equal(after[root], expected):
                raise ValueError(f"Noncontiguous {field} history or invalid episode reset")

    if previous is not None:
        check(previous, {k: v[:1] for k, v in block.items()})
    check({k: v[:-1] for k, v in block.items()}, {k: v[1:] for k, v in block.items()})
    # Consumers may modify a returned block. Keep the independent seam check.
    return {k: v[-1:].copy() for k, v in block.items()}


class StreamWriter:
    def __init__(self, out, policy, model, encoder, seed):
        self.out = Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.seed = int(seed)
        self.count = 0
        self._previous = self._source = None
        self._closed = False
        for name, state in zip(_FROZEN[:2], (policy, model)):
            (self.out / name).write_bytes(serialization.to_bytes(state))
        encoder.save(self.out / "encoder.npz")
        self._hashes = {name: sha256((self.out / name).read_bytes()).hexdigest()
                        for name in _FROZEN}

    def append(self, factual):
        if self._closed:
            raise RuntimeError("Stream already closed")
        shape = _shape(factual)
        if shape[1] not in (16, 256) or (self._source is not None and shape != self._source):
            raise ValueError("Expected fixed blocks of 256 lanes (16 for synthetic tests)")
        block = {k: np.asarray(v[:, :40]) for k, v in factual.items()}
        tail = _validate(block, self._previous)
        name = _name(self.count)
        with (self.out / name).open("xb") as fp:
            np.savez_compressed(fp, **block)
        self._hashes[name] = sha256((self.out / name).read_bytes()).hexdigest()
        self._previous, self._source = tail, shape
        self.count += 1

    def close(self):
        if self._closed:
            return
        if not self.count:
            raise ValueError("Cannot finalize an empty stream")
        steps, source = self._source
        manifest = dict(version=1, seed=self.seed, count=self.count, steps=steps,
                        source_lanes=source, lanes=min(40, source), dev_lanes=DEV_LANES,
                        sha256=self._hashes)
        tmp = self.out / "manifest.tmp"
        tmp.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp.replace(self.out / "manifest.json")
        self._closed = True


class StreamReader:
    dev_lanes = DEV_LANES

    def __init__(self, out):
        self.out = Path(out)
        meta = self.manifest = json.loads((self.out / "manifest.json").read_text())
        ints = ("version", "seed", "count", "steps", "source_lanes", "lanes")
        if (set(meta) != {*ints, "dev_lanes", "sha256"}
                or any(type(meta[k]) is not int for k in ints)
                or meta["version"] != 1 or meta["count"] < 1 or meta["steps"] < 1
                or meta["source_lanes"] not in (16, 256)
                or meta["lanes"] != min(40, meta["source_lanes"])
                or meta["dev_lanes"] != list(DEV_LANES)):
            raise ValueError("Invalid stream manifest or development split")
        self.seed, self.count = meta["seed"], meta["count"]
        self.steps, self.lanes = meta["steps"], meta["lanes"]
        self.train_lanes = tuple(range(len(DEV_LANES), self.lanes))
        files = {p.name for p in self.out.glob("block-*.npz")}
        if (len(files) != self.count or files != {_name(i) for i in range(self.count)}
                or set(meta["sha256"]) != files.union(_FROZEN)):
            raise ValueError("Missing, unordered or unexpected stream files")
        self._read("encoder.npz")
        self.encoder = event_features.load(self.out / "encoder.npz")

    def _read(self, name):
        payload = (self.out / name).read_bytes()
        if sha256(payload).hexdigest() != self.manifest["sha256"][name]:
            raise ValueError(f"Stream checksum mismatch for {name}")
        return payload

    def restore(self, policy, model):
        """Reattach the caller's apply functions and optimizer transformations."""
        def restore_one(template, name):
            state = serialization.from_bytes(template, self._read(name))
            shapes = lambda tree: [np.shape(a) for a in jax.tree_util.tree_leaves(tree)]
            if shapes(state) != shapes(template):
                raise ValueError(f"Checkpoint shape mismatch for {name}")
            return jax.device_put(state)

        return restore_one(policy, "policy.msgpack"), restore_one(model, "model.msgpack")

    def __len__(self):
        return self.count

    def __iter__(self):
        previous = None
        for i in range(self.count):
            with np.load(BytesIO(self._read(_name(i))), allow_pickle=False) as archive:
                if len(archive.files) != len(_FIELDS) or set(archive.files) != _FIELDS:
                    raise ValueError("Unexpected fields in factual archive")
                block = {k: archive[k] for k in archive.files}
            if _shape(block) != (self.steps, self.lanes):
                raise ValueError(f"Wrong shape for block {i}")
            previous = _validate(block, previous)
            yield block
