"""Causal event encoder tests on synthetic, packed factual transitions."""

from pathlib import Path
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from experiments.event_features import EventEncoder, load
from models.clean_search import BranchTransformer, CONTEXT, OBS_SIZE


def _block(t=128, b=8):
    shape = (t, b)
    block = dict(action=np.zeros(shape, np.int32), reward=np.zeros(shape, np.float32),
                 done=np.zeros(shape, bool), tick=np.indices(shape)[0], lane=np.indices(shape)[1])
    for name, n, dtype in (('terrain', 63, np.uint8), ('mob', 63, np.uint8), ('player', 22, np.float32)):
        block['root_' + name] = np.zeros((*shape, CONTEXT, n), dtype)
        block[name] = np.zeros((*shape, n), dtype)
    return block


def _training():
    block = _block()
    block['root_player'][:, 1::2, :, 0] = .5
    block['player'][:, 1::2, 0] = .5
    block['player'][::8, :, 2] = .6
    block['terrain'][1::8] = 4
    block['mob'][2::8] = 9
    block['reward'][::20] = 1.
    return block


class TestEventFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.params = BranchTransformer(width=8).init(
            jax.random.PRNGKey(31), jnp.zeros((1, CONTEXT, OBS_SIZE)))
        cls.encoder = EventEncoder(cls.params, seed=5).calibrate(_training())

    def assertSame(self, first, second):
        for key in ('salience', 'context', 'event'):
            np.testing.assert_array_equal(first[key], second[key])

    def test_admission_and_codes(self):
        block = _training()
        block['reward'][:] = 1
        block['prev_reward'] = np.zeros_like(block['reward'])
        out = self.encoder.transform(block)
        self.assertTrue(np.all((out['context'] >= 0) & (out['context'] < 64)))
        self.assertNotEqual(out['context'][0, 0], out['context'][0, 1])
        self.assertTrue(np.all((out['event'] >= 0) & (out['event'] < 64)))
        # Equal reward, different observed player/grid/occupancy changes.
        self.assertEqual(len(np.unique(out['event'][:4, 0])), 4)
        for values in out.values():
            self.assertEqual(values.shape, block['reward'].shape)
            self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.all(out['salience'] >= 2))

    def test_no_future_or_outcome_in_context(self):
        block = _training()
        before = self.encoder.transform(block)
        for key in ('player', 'mob', 'terrain', 'action', 'reward', 'done'):
            block[key][10:] = 1
        block['root_player'][11:] = .7
        after = self.encoder.transform(block)
        np.testing.assert_array_equal(before['context'][:11], after['context'][:11])
        for key in before:
            np.testing.assert_array_equal(before[key][:10], after[key][:10])
        self.assertSame(before, self.encoder.transform(_training()))

    def test_reward_onsets_and_reset(self):
        block = _block(8, 1)
        block['reward'][:, 0] = [0., .1, 1., 1., -1., -1., -1., 0.]
        block['done'][5] = True
        out = self.encoder.transform(block)
        np.testing.assert_array_equal(np.where(out['salience'][:, 0] >= 2)[0], [2, 4, 6])
        other = EventEncoder(self.params, seed=5, reward_trigger=False).calibrate(_training())
        self.assertTrue(np.all(other.transform(block)['salience'] <= .25))
        for a, b in zip(other.fit, self.encoder.fit):
            np.testing.assert_array_equal(a, b)

    def test_chunk_boundaries(self):
        block = _training()
        block['reward'][62:68] = 1
        block['prev_reward'] = np.zeros_like(block['reward'])
        block['prev_reward'][1:] = block['reward'][:-1]
        full = self.encoder.transform(block)
        subset = self.encoder.transform({k: v[64:, 2:] for k, v in block.items()})
        self.assertSame({k: v[64:, 2:] for k, v in full.items()}, subset)

    def test_quiet_calibration_and_random_floor(self):
        encoder = EventEncoder(self.params).calibrate(_block(1, 1))
        block = _block()
        block['player'][:, :, 0] += 1e-7
        out = encoder.transform(block)
        self.assertTrue(np.all(out['salience'] <= .25))
        self.assertTrue(0 < np.count_nonzero(out['event'] >= 0) < 20)
        np.testing.assert_array_equal(out['event'] < 0, out['salience'] == 0)
        block['terrain'][:] = 5
        self.assertTrue(np.all(encoder.transform(block)['salience'] > 1))

    def test_frozen_roundtrip(self):
        with self.assertRaises(RuntimeError):
            self.encoder.calibrate(_training())
        with self.assertRaises(RuntimeError):
            EventEncoder(self.params).transform(_block())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'codebook.npz'
            self.encoder.save(path)
            restored = load(path)
        self.assertSame(self.encoder.transform(_training()), restored.transform(_training()))


if __name__ == '__main__':
    unittest.main()
