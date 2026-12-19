import unittest

import jax
import jax.numpy as jnp
import numpy as np

from experiments.gtrxl_memory import GTrXLMemory, initial_cache


class GTrXLMemoryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.module = GTrXLMemory(width=12, heads=3, memory_length=3)
        cls.empty = initial_cache(2, width=12, memory_length=3)
        cls.x = jax.random.normal(jax.random.PRNGKey(91), (8, 2, 9))
        cls.resets = jnp.zeros((8, 2), dtype=bool).at[3, 1].set(True).at[5, 0].set(True)
        cls.params = cls.module.init(jax.random.PRNGKey(20), cls.empty, cls.x, cls.resets)

    def test_parallel_replay_matches_stepwise_acting_and_split_segments(self):
        run = self.module.apply
        cache, replay = run(self.params, self.empty, self.x, self.resets)

        def one_step(cache, frame):
            x, done = frame
            next_cache, y = run(self.params, cache, x[None], done[None])
            return next_cache, y[0]

        step_cache, act = jax.lax.scan(one_step, self.empty, (self.x, self.resets))
        np.testing.assert_allclose(act, replay, atol=2e-6)
        for online, batched in zip(step_cache, cache):
            np.testing.assert_allclose(online, batched, atol=2e-6)

        prefix, _ = run(self.params, self.empty, self.x[:4], self.resets[:4])
        _, continuation = run(self.params, prefix, self.x[4:], self.resets[4:])
        np.testing.assert_allclose(continuation, replay[4:], atol=2e-6)

    def test_history_changes_outputs_within_window_and_cannot_cross_reset(self):
        _, reference = self.module.apply(self.params, self.empty, self.x, self.resets)
        changed = self.x.at[1].multiply(-4)
        _, alternative = self.module.apply(self.params, self.empty, changed, self.resets)
        np.testing.assert_allclose(reference[0], alternative[0], atol=1e-7)  # future input
        self.assertGreater(float(jnp.max(jnp.abs(reference[2] - alternative[2]))), 1e-4)
        np.testing.assert_allclose(reference[3:, 1], alternative[3:, 1], atol=1e-7)
        np.testing.assert_allclose(reference[5:, 0], alternative[5:, 0], atol=1e-7)
        # World zero at tick four can still see tick one across the full window.
        self.assertGreater(float(jnp.max(jnp.abs(reference[4, 0] - alternative[4, 0]))), 1e-5)
        no_resets = jnp.zeros_like(self.resets)
        _, orig = self.module.apply(self.params, self.empty, self.x, no_resets)
        _, altered = self.module.apply(self.params, self.empty, changed, no_resets)
        np.testing.assert_allclose(orig[5:], altered[5:], atol=1e-7)

    def test_erasing_history_matches_a_reset_on_every_frame(self):
        _, erased = self.module.apply(self.params, self.empty, self.x, self.resets, erase_history=True)
        cache, only_current = self.module.apply(self.params, self.empty, self.x, jnp.ones_like(self.resets))
        np.testing.assert_allclose(erased, only_current, atol=1e-7)
        np.testing.assert_array_equal(cache.length, np.ones(2, dtype=np.int32))

    def test_replay_backpropagates_into_history_and_relative_attention(self):
        # At tick 4, only world 0 can still attend to tick 1.
        def objective(params, observations):
            _, y = self.module.apply(params, self.empty, observations, self.resets)
            return jnp.sum(y[4] * jnp.arange(1, 13))

        dp, dx = jax.grad(objective, argnums=(0, 1))(self.params, self.x)
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(dp)))
        self.assertGreater(float(jnp.linalg.norm(dp["params"]["relative_projection"]["kernel"])), 1e-5)
        self.assertGreater(float(jnp.linalg.norm(dx[1, 0])), 1e-5)
        np.testing.assert_array_equal(dx[1, 1], 0)
        np.testing.assert_array_equal(dx[5:], 0)


if __name__ == "__main__":
    unittest.main()
