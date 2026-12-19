"""CPU tests for the learned replay sampler. No Craftax environment required."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from experiments.meta_replay import init_meta, select_meta, update_meta
from models.clean_search import BranchTransformer, surprise_groups, unpack


def _batch(reward):
    n = len(reward)
    grid = jnp.zeros((n, 63), jnp.uint8)
    player = jnp.zeros((n, 22))
    return dict(terrain=grid, mob=grid, player=player,
                action=jnp.arange(n) % 2, done=jnp.zeros(n, bool),
                reward=jnp.asarray(reward, jnp.float32))


def _forward(w, b):
    n = b['action'].shape[0]
    return dict(terrain=jnp.zeros((n, 63, 17)), mob=jnp.zeros((n, 63, 16)),
                counts=jnp.zeros((n, 16, 10)), facing=jnp.zeros((n, 4)),
                light=jnp.zeros(n), sleep=jnp.zeros(n), done=jnp.zeros(n),
                reward=jnp.broadcast_to(w, (n,)))


class TestMetaReplay(unittest.TestCase):
    def setUp(self):
        self.initial = init_meta(jax.random.PRNGKey(0))

    def assertFinite(self, state):
        for leaf in jax.tree_util.tree_leaves(state):
            self.assertTrue(np.isfinite(np.asarray(leaf)).all())

    def test_initial_top_k_matches_surprise(self):
        self.assertFinite(self.initial)
        self.assertEqual(int(self.initial.step), 0)
        errors = jnp.arange(256 * 8, dtype=jnp.float32).reshape(256, 8)
        indices = jax.jit(select_meta, static_argnums=3)(
            self.initial, jnp.arange(256) % 17, errors, 32)
        np.testing.assert_array_equal(indices, np.arange(255, 223, -1))

    def test_probe_controls_ranking_at_equal_surprise(self):
        # Both groups have identical errors. Only one virtual update moves
        # the shared reward predictor toward a given probe target.
        pool = _batch([.5, -.5] * 32)
        w = jnp.array(0.)
        errors = surprise_groups(_forward(w, pool), pool)
        np.testing.assert_allclose(errors[0], errors[1])
        step = jax.jit(lambda s, b, p: update_meta(s, w, b, p, _forward))
        for target in (.5, -.5, 0.):
            learned = step(self.initial, pool, _batch([target] * 4))
            self.assertFinite(learned)
            self.assertEqual(int(learned.step), 1)
            restored = serialization.from_bytes(self.initial, serialization.to_bytes(learned))
            for a, b in zip(jax.tree_util.tree_leaves(learned), jax.tree_util.tree_leaves(restored)):
                np.testing.assert_array_equal(a, b)
            picked = select_meta(restored, pool['action'], errors, 32)
            self.assertEqual(len(np.unique(picked)), 32)
            if target:
                np.testing.assert_array_equal(pool['reward'][picked], target)

    def test_native_world_step(self):
        def native(rewards):
            b = _batch(rewards)
            for name in ('terrain', 'mob', 'player'):
                b['root_' + name] = jnp.repeat(b[name][:, None], 4, axis=1)
            return b

        net = BranchTransformer(width=8)
        pool, probe = native([.5, -.5] * 4), native([.1, .2])
        p = net.init(jax.random.PRNGKey(1), unpack(pool))

        def forward(params, b):
            return net.apply(params, unpack(b), selected_actions=b['action'])

        step = jax.jit(lambda s, w, b, v: update_meta(s, w, b, v, forward))
        learned = step(self.initial, p, pool, probe)
        self.assertFinite(learned)
        self.assertGreater(float(jnp.linalg.norm(learned.params['readout'])), 0.)


if __name__ == '__main__':
    unittest.main()
