"""CPU sampler checks. Use --toy to run the separate online regression experiment."""
import sys
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from experiments.clean_replay import (
    action_surprise, init_progress, progress_weights, select_indices, update_progress,
)


class CleanReplayTest(unittest.TestCase):
    def test_raw_and_singletons(self):
        a = jnp.arange(8)
        x = jnp.asarray([1., 4., 2., 5., 3., 5., 2., 2.])
        for mode in ("raw", "action", "progress"):
            idx = select_indices(mode, a, x, 3, init_progress(1))
            np.testing.assert_array_equal(idx, [3, 5, 1])
        self.assertEqual(select_indices("action", a, x, 0).shape, (0,))
        with self.assertRaises(ValueError):
            select_indices("progress", a, x, 3)

    def test_ties_are_reproducible_and_distinct(self):
        a = jnp.arange(256) % 17
        x = jnp.ones((256, 3))
        for mode in ("raw", "action", "progress"):
            pick = jax.jit(lambda key: select_indices(mode, a, x, 32, init_progress(3), key))
            i = pick(jax.random.PRNGKey(0))
            np.testing.assert_array_equal(i, pick(jax.random.PRNGKey(0)))
            self.assertEqual(len(np.unique(i)), 32)
            self.assertTrue(np.all((i >= 0) & (i < 256)))
            self.assertFalse(np.array_equal(i, pick(jax.random.PRNGKey(1))))

    def test_counts_and_zero_support(self):
        a = jnp.asarray([3, 3, 4])
        x = jnp.asarray([[0., 2.], [4., 2.], [2., 8.]])
        n, loss = action_surprise(a, x)
        np.testing.assert_array_equal(n[2:5], [0, 2, 1])
        np.testing.assert_array_equal(loss[2:5], [[0., 0.], [2., 2.], [2., 8.]])
        state = update_progress(init_progress(2), a, x, jnp.zeros_like(x))
        # One update is insufficient to distinguish progress from noise.
        np.testing.assert_array_equal(progress_weights(state), np.ones((17, 2)))

    def test_unpredictable_vs_learnable_and_same_action_features(self):
        # Two arbitrary IDs. Both produce prediction errors. One is noisier,
        # with no repeatable gain. The other shows held-out improvement.
        actions = jnp.repeat(jnp.array([8, 13]), 128)
        high = jnp.linspace(12., 13., 128)
        low = jnp.linspace(1., 2., 128)
        x = jnp.stack((jnp.concatenate([high, low]), jnp.zeros(256)), axis=1)
        probe = jnp.repeat(jnp.array([8, 13]), 32)

        def step(state, i):
            before = jnp.ones((64, 2))
            noise = jnp.where(i % 2 == 0, .75, 1. / .75)
            after = before.at[:, 0].set(jnp.where(probe == 8, noise, .75))
            return update_progress(state, probe, before, after), None

        @jax.jit
        def run(a, losses):
            state, _ = jax.lax.scan(step, init_progress(2), jnp.arange(64))
            def selected(mode, data):
                idx = select_indices(mode, a, data, 32, state)
                return (a[idx] == 13).sum()
            return (progress_weights(state), selected("raw", losses),
                    selected("action", losses), selected("progress", losses),
                    selected("progress", losses[:, ::-1]))

        w, raw, ranked, progress, unrelated = run(actions, x)
        self.assertEqual(int(raw), 0)
        self.assertLessEqual(abs(int(ranked) - 16), 1)
        self.assertGreater(int(progress), int(ranked) + 3)
        self.assertEqual(int(unrelated), int(ranked))
        self.assertEqual(float(w[8, 0]), 1.)
        self.assertGreater(float(w[13, 0]), 1.1)
        np.testing.assert_array_equal(w[:, 1], 1.)
        self.assertTrue(np.all((w >= 1.) & (w <= 1.25)))


def toy_regression():
    """Two equally likely actions, with a noisy or a learnable scalar target.

    All modes train a two-coefficient linear model on shared random streams.
    The toy deliberately gives the unpredictable action much higher variance.
    The sampler sees the error and action ID, never the generating rule.
    """
    def sample(key, n):
        ka, kx, ky = jax.random.split(key, 3)
        action = jax.random.bernoulli(ka, shape=(n,)).astype(jnp.int32)
        x = jax.random.uniform(kx, (n,), minval=.5, maxval=1.5)
        y = jnp.where(action == 0, 5. * jax.random.normal(ky, (n,)), x)
        return action, x, y

    def loss(w, batch):
        a, x, y = batch
        return (w[a] * x - y)**2

    def experiment(seed, mode):
        def update(carry, key):
            w, state = carry
            ku, kc, kp = jax.random.split(key, 3)
            uniform, candidates, probe = sample(ku, 96), sample(kc, 256), sample(kp, 256)
            if mode == "uniform":
                idx = jnp.arange(32)
            else:
                idx = select_indices(mode, candidates[0], loss(w, candidates), 32, state)
            batch = tuple(jnp.concatenate((u, c[idx])) for u, c in zip(uniform, candidates))
            new_w = w - .015 * jax.grad(lambda v: loss(v, batch).mean())(w)
            state = update_progress(state, probe[0], loss(w, probe), loss(new_w, probe))
            return (new_w, state), candidates[0][idx].sum()

        initial = (jnp.zeros((2,)), init_progress(1, n_actions=2))
        (w, _), picks = jax.lax.scan(update, initial, jax.random.split(seed, 100))
        return picks.mean(), (w[1] - 1.)**2, w[0]**2

    seeds = jax.random.split(jax.random.PRNGKey(20261211), 32)
    print("mode,learnable_picks_of_32,learnable_slope_sqerr,noise_slope_sqerr")
    for mode in ("uniform", "raw", "action", "progress"):
        results = jax.jit(jax.vmap(lambda seed: experiment(seed, mode)))(seeds)
        print(mode, *(f"{float(x.mean()):.8f}" for x in results), sep=",")


if __name__ == "__main__":
    if sys.argv[1:] == ["--toy"]:
        toy_regression()
    else:
        unittest.main()
