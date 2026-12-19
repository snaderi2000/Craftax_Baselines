"""CPU integrity and checkpoint tests for the paired offline stream."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax

from experiments.event_features import EventEncoder
from experiments.stream import StreamReader, StreamWriter
from models.clean_search import BranchTransformer, CONTEXT, OBS_SIZE


def _data(lanes=16):
    """Eight steps with a reset inside block one and another on its last row."""
    shape = (8, lanes)
    block = dict(action=np.zeros(shape, np.int32), reward=np.zeros(shape, np.float32),
                 done=np.zeros(shape, bool))
    block["done"][1, 0] = block["done"][3, 9] = True
    block["reward"][:] = np.arange(lanes)
    for key, width, dtype in (("terrain", 63, np.uint8), ("mob", 63, np.uint8),
                              ("player", 22, np.float32)):
        root = block["root_" + key] = np.zeros((*shape, CONTEXT, width), dtype)
        target = block[key] = np.zeros((*shape, width), dtype)
        for t in range(8):
            target[t, :, 0] = t + 1
            if t:
                root[t, :, :-1] = root[t - 1, :, 1:]
                root[t, :, -1] = target[t - 1]
                root[t, block["done"][t - 1]] = 9
    return block


def _parts(block):
    return ({k: v[:4] for k, v in block.items()}, {k: v[4:] for k, v in block.items()})


class TestStream(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        net = BranchTransformer(width=8)
        params = net.init(jax.random.PRNGKey(5), jnp.zeros((1, CONTEXT, OBS_SIZE)))
        cls.encoder = EventEncoder(params, seed=3).calibrate(
            {k: v[:, 8:] for k, v in _data().items()})
        cls.base = TrainState.create(apply_fn=net.apply, params=params, tx=optax.adam(1e-3))
        cls.warm = cls.base.apply_gradients(grads=jax.tree_util.tree_map(jnp.ones_like, params))

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "stream"
        self.writer = StreamWriter(self.out, self.base, self.warm, self.encoder, 42)

    def _save(self, lanes=16):
        a, b = _parts(_data(lanes))
        self.writer.append(a)
        self.writer.append(b)
        self.writer.close()
        return a, b

    def test_roundtrip_with_optimizer_and_frozen_encoder(self):
        expected = self._save()
        reader = StreamReader(self.out)
        self.assertEqual((reader.seed, reader.steps, reader.lanes, len(reader)), (42, 4, 16, 2))
        self.assertEqual(reader.dev_lanes, tuple(range(8)))
        self.assertEqual(reader.train_lanes, tuple(range(8, 16)))
        for origin, restored in zip((self.base, self.warm), reader.restore(self.warm, self.base)):
            self.assertEqual(int(origin.step), int(restored.step))
            for a, b in zip(jax.tree_util.tree_leaves(origin), jax.tree_util.tree_leaves(restored)):
                np.testing.assert_array_equal(a, b)
        for original, actual in zip(expected, reader):
            for key in original:
                np.testing.assert_array_equal(original[key], actual[key])
            np.testing.assert_array_equal(self.encoder.transform(original)["event"],
                                          reader.encoder.transform(actual)["event"])
        self.assertEqual(len(list(reader)), 2)
        with self.assertRaises(RuntimeError):
            self.writer.append(expected[0])

    def test_slice_preserves_lane_order_and_terminal_successors(self):
        original = self._save(256)
        for before, after in zip(original, StreamReader(self.out)):
            for key in before:
                np.testing.assert_array_equal(before[key][:, :40], after[key])

    def test_writer_rejects_broken_history_and_extra_fields(self):
        a, b = _parts(_data())
        with self.assertRaises(ValueError):
            self.writer.append(dict(a, delta=a["reward"]))
        self.writer.append(a)
        b["root_player"][0, 9, 0] = 0  # failed reset on the seam
        with self.assertRaisesRegex(ValueError, "Noncontiguous"):
            self.writer.append(b)
        self.assertFalse((self.out / "manifest.json").exists())

    def test_checksum_for_block_and_optimizer(self):
        self._save()
        for name in ("block-000001.npz", "model.msgpack"):
            with (self.out / name).open("ab") as fp:
                fp.write(b"corrupt")
        reader = StreamReader(self.out)
        with self.assertRaisesRegex(ValueError, "checksum"):
            list(reader)
        with self.assertRaisesRegex(ValueError, "checksum"):
            reader.restore(self.base, self.base)

    def test_reject_malformed_archives_even_with_recomputed_digest(self):
        _, b = self._save()
        path = self.out / "block-000001.npz"
        manifest = self.out / "manifest.json"
        meta = json.loads(manifest.read_text())
        wrong = b["root_mob"].copy()
        wrong[0, 0, 0, 0] += 1
        for bad in (dict(b, trail=b["action"]), dict(b, player=b["player"][..., :-1]),
                    dict(b, root_mob=wrong)):
            np.savez_compressed(path, **bad)
            meta["sha256"][path.name] = sha256(path.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(meta))
            with self.assertRaises(ValueError):
                list(StreamReader(self.out))


if __name__ == "__main__":
    unittest.main()
