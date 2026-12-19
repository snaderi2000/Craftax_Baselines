import unittest

import jax
import jax.numpy as jnp
import numpy as np

from train_trail_epo import ConditionalHead, DEFAULTS, evolve, new_bank, targets


class TrailEpoTests(unittest.TestCase):
    def test_selection_uses_win_rate_and_preserves_master_and_elites(self):
        cfg = {**DEFAULTS, "population_size": 4, "min_episodes": 2}
        bank = new_bank(12, cfg)
        totals = np.array([[10, 100, 40, 20, 10], [9, 40, 30, 18, 10]])
        children, elites = evolve(bank, totals, cfg, 3, 0)
        self.assertEqual(elites, [4, 3])
        np.testing.assert_array_equal(children[[0, 3, 4]], bank[[0, 3, 4]])
        self.assertFalse(np.array_equal(children[1:3], bank[1:3]))
        self.assertTrue(np.all(np.abs(children) <= 1.))
        totals[0, 2] = 1
        with self.assertRaises(ValueError):
            evolve(bank, totals, cfg, 3, 0)

    def test_master_starts_as_parent_and_can_learn_while_followers_differ(self):
        module = ConditionalHead(12)
        x = jnp.arange(16, dtype=jnp.float32)[None]
        zero = jnp.zeros((1, 8))
        params = module.init(jax.random.PRNGKey(175), x, zero)
        policy, value = module.apply(params, x, zero)
        np.testing.assert_array_equal(policy, jnp.zeros_like(policy))
        np.testing.assert_array_equal(value, jnp.zeros_like(value))
        follower, _ = module.apply(params, x, zero + 1)
        self.assertGreater(float(jnp.max(jnp.abs(follower - policy))), 1e-6)
        grads = jax.grad(lambda p: module.apply(p, x, zero)[0][0, 0])(params)
        self.assertGreater(float(jnp.linalg.norm(grads["params"]["common"]["kernel"])), 0.)

    def test_trajectory_credit_stops_at_terminal_and_downweights_off_policy_steps(self):
        reward = jnp.array([0., 1., 10.])
        done = jnp.array([False, True, False])
        v = jnp.zeros_like(reward)
        adv, returns = targets(reward, done, v, 2., jnp.ones_like(v), .5, 1.)
        np.testing.assert_allclose(adv, [.5, 1., 11.])
        np.testing.assert_allclose(returns, adv)
        _, corrected = targets(reward, done, v, 2., jnp.array([1., .2, 1.]), .5, 1.)
        np.testing.assert_allclose(corrected, [.1, .2, 11.])


if __name__ == "__main__":
    unittest.main()
