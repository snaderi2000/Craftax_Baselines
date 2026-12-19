"""CPU and JIT checks for fixed movement and learnable surprise replay."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from experiments.clean_replay import select_indices
from experiments.followup_replay import (
    init_learning, learning_weights, select_fixed, select_learnable, update_learning,
)


class FollowupReplayTest(unittest.TestCase):
    def test_fixed_matches_reference_with_backfill_and_ties(self):
        sample = jax.jit(lambda a, x: select_fixed(a, x, 32))
        rng = np.random.default_rng(12)
        errors = rng.integers(0, 4, (256, 8)).astype(np.float32)
        for n in [0, 1, 7, 8, 9, 64, 232, 233, 255, 256]:
            with self.subTest(movement=n):
                a = rng.permutation(np.r_[rng.integers(1, 5, n),
                                         rng.choice([0, 5, 6, 16], 256-n)]).astype(np.int32)
                m = (a >= 1) & (a <= 4)
                order = np.argsort(-errors.sum(1), kind="stable")
                take = min(n, max(8, 32 - (256 - n)))
                expected = np.r_[order[m[order]][:take], order[~m[order]][:32-take]]
                idx = np.asarray(sample(a, errors))
                self.assertEqual(idx.dtype, np.int32)
                self.assertEqual(len(np.unique(idx)), 32)
                np.testing.assert_array_equal(np.sort(idx), np.sort(expected))

    def test_neutral_is_raw_with_no_quotas(self):
        a = jnp.arange(256) % 17
        x = jnp.zeros((256, 8)).at[:, 4].set(((a >= 1) & (a <= 4)).astype(jnp.float32))
        state = init_learning()
        idx = select_learnable(state, a, x, 32)
        np.testing.assert_array_equal(idx, select_indices("raw", a, x, 32))
        self.assertEqual(int(x[idx].sum()), 32)
        self.assertEqual(int(x[select_fixed(a, x, 32)].sum()), 8)
        for k in (0, 256):
            for rows in (select_fixed(a, x, k), select_learnable(state, a, x, k)):
                self.assertEqual(len(np.unique(rows)), k)
        for k in (-1, 257):
            with self.assertRaises(ValueError):
                select_fixed(a, x, k)
            with self.assertRaises(ValueError):
                select_learnable(state, a, x, k)
        with self.assertRaises(ValueError):
            update_learning(state, a, x, x[:-1])

    def test_progress_is_action_and_group_specific(self):
        # At first the larger errors win every slot. Only group 2 of action
        # 13 improves consistently, with a small 0.2% reduction per probe.
        a = jnp.repeat(jnp.array([7, 13]), 128)
        x = jnp.zeros((256, 8)).at[:, 2].set(jnp.where(a == 7, 2., 1.))
        before = jnp.ones_like(x)

        def step(state, i):
            # Reciprocal changes alternate between sizable gain and regression.
            noisy = jnp.where(i % 2 == 0, .8, 1.25)
            after = before.at[:, 2].set(jnp.where(a == 7, noisy, .998))
            after = after.at[:, 3].set(1.1).at[:, 4].set(1.-1e-7)
            return update_learning(state, a, before, after), None

        @jax.jit
        def run(state, data):
            state, _ = jax.lax.scan(step, state, jnp.arange(32))
            return (learning_weights(state), select_learnable(state, a, data, 32),
                    select_learnable(state, a, data[:, ::-1], 32))

        state = init_learning()
        base = select_indices("raw", a, x, 32)
        weights, idx, unrelated = run(state, x)
        self.assertTrue(np.all((weights >= 1.) & (weights <= 4.)))
        self.assertGreater(float(weights[13, 2]), 2.)
        np.testing.assert_array_equal(weights.at[13, 2].set(1.), np.ones((17, 8)))
        self.assertEqual(int((a[base] == 7).sum()), 32)
        self.assertEqual(int((a[idx] == 13).sum()), 32)
        np.testing.assert_array_equal(unrelated, base)
        self.assertEqual(idx.dtype, jnp.int32)
        self.assertEqual(len(np.unique(idx)), 32)

    def test_sparse_stale_and_zero_signal(self):
        before = jnp.ones((256, 8))
        a = jnp.zeros(256, jnp.int32).at[-1].set(16)
        update = jax.jit(update_learning)
        first = update(init_learning(), a, before, before * .9)
        np.testing.assert_array_equal(learning_weights(first), np.ones((17, 8)))
        state = first
        for _ in range(15):
            state = update(state, a, before, before * .9)
        w = learning_weights(state)
        self.assertGreater(float(w[0, 0]), float(w[16, 0]))
        self.assertGreater(float(w[16, 0]), 1.)
        zeros = jnp.zeros_like(before)
        for _ in range(128):
            state = update(state, a*0 + 3, zeros, zeros)
        np.testing.assert_array_equal(learning_weights(state), np.ones((17, 8)))


if __name__ == "__main__":
    unittest.main()
