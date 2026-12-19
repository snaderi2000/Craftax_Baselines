import unittest

from train_fresh_epo import FreshPolicy, episode_code, fresh_settings, new_bank, select_bank, score_bank
import jax
import jax.numpy as jnp
import numpy as np


class FreshEpoTest(unittest.TestCase):
    def test_master_equivalence_bptt_and_follower_history(self):
        policy = FreshPolicy(16, 4, .35)
        obs = jax.random.normal(jax.random.PRNGKey(10), (5, 3, 20))
        reset = jnp.zeros((5, 3), bool).at[2, 1].set(True)
        genes = jax.random.uniform(jax.random.PRNGKey(11), (5, 3, 4), minval=-1)
        hidden = jnp.ones((3, 16))
        params = policy.init(jax.random.PRNGKey(12), hidden, obs, reset, genes)["params"]
        h, logits, value, master_logits, master_value = policy.apply(
            {"params": params}, hidden, obs, reset, genes, method=policy.both)
        baseline = policy.apply({"params": params}, hidden, obs, reset, jnp.zeros_like(genes), followers=False,
                                method=policy.both)
        for actual, expected in zip((h, master_logits, master_value), baseline[:3]):
            np.testing.assert_array_equal(actual, expected)
        self.assertGreater(float(jnp.linalg.norm(logits-master_logits)), .001)
        self.assertGreater(float(jnp.linalg.norm(value-master_value)), .001)
        full_zero = policy.apply({"params": params}, hidden, obs, reset, jnp.zeros_like(genes))
        np.testing.assert_array_equal(full_zero[1], master_logits)
        np.testing.assert_array_equal(full_zero[2], master_value)
        def objective(p):
            _, l, v = policy.apply({"params": p}, hidden, obs, reset, genes*0)
            return v[-1].sum() + l[-1, :, 2].sum()
        gradients = jax.grad(objective)(params)
        for name in ("encoder", "memory", "actor", "value", "logits", "critic"):
            self.assertGreater(float(sum(jnp.sum(jnp.abs(a)) for a in jax.tree_util.tree_leaves(gradients[name]))), 0.)
        # A sequence replay matches stepwise online policy and honors reset before observation.
        outputs = []
        for t in range(len(obs)):
            hidden, logits, _ = policy.apply({"params": params}, hidden, obs[t:t+1], reset[t:t+1], genes[t:t+1])
            outputs.append(logits)
        full = policy.apply({"params": params}, jnp.ones((3,16)), obs, reset, genes)
        np.testing.assert_allclose(jnp.concatenate(outputs), full[1], rtol=1e-5, atol=1e-6)

    def test_episode_boundary_assignment_and_balanced_selection(self):
        z = jnp.zeros((2, 3))
        start = jnp.array([True, True]); old_version = jnp.array([-1, -1])
        code, version, cohort = episode_code(start, z, old_version, ~start, z+1, 0)
        np.testing.assert_array_equal(cohort, [True, True])
        code, version, cohort = episode_code(jnp.array([True, False]), code, version, cohort, z+1, 0)
        np.testing.assert_array_equal(cohort, [False, True])
        # Old episodes retain code and old selection attribution even after bank replacement.
        code, version, cohort = episode_code(jnp.array([True, False]), code, version, cohort, z+2, 1)
        np.testing.assert_array_equal(code[:, 0], [2, 1])
        np.testing.assert_array_equal(version, [1, 0])
        cfg = fresh_settings({"online": {"population_size": 4, "min_episodes": 4, "elite_count": 2}})
        bank = new_bank(91, cfg)
        totals = np.array([[4,4,4,4,4], [0,0,0,1,0], [50,42,62,41,25]])
        offspring, elites = select_bank(bank, totals, cfg, 1, 0)
        self.assertEqual(elites, [3,2])
        np.testing.assert_array_equal(offspring[[0,2,3]], bank[[0,2,3]])
        self.assertGreater(score_bank(totals, cfg)[3], score_bank(totals, cfg)[2])


if __name__ == "__main__":
    unittest.main()
