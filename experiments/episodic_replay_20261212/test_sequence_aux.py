"""Run on CPU with JAX_PLATFORMS=cpu python -m unittest test_sequence_aux."""

import unittest

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from models.sequence_aux import MAX_SHARED_LR, _metrics, eval_aux, init_aux, update_aux
from ppo_rnn_og import ActorCriticRNN


def assert_tree_equal(left, right):
    assert jax.tree_util.tree_structure(left) == jax.tree_util.tree_structure(right)
    for a, b in zip(jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)):
        np.testing.assert_array_equal(a, b)


class SequenceAuxTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        net = ActorCriticRNN(17, {"LAYER_SIZE": 16, "GRU_CONCAT_OBSERVATION": True})
        inputs = (jnp.zeros((1, 2, 1345)), jnp.ones((1, 2), bool))
        variables = net.init(jax.random.PRNGKey(1), jnp.zeros((2, 16)), inputs)
        cls.policy = TrainState.create(
            apply_fn=net.apply, params=variables, tx=optax.adam(1e-3)
        )
        cls.aux = init_aux(jax.random.PRNGKey(2), 16)
        cls.batch = {
            "obs": jax.random.normal(jax.random.PRNGKey(3), (2, 32, 1345)),
            "reset": jnp.zeros((2, 32), bool).at[:, 10].set(True),
            "labels": jnp.zeros((2, 4, 64)).at[0, :, 5].set(1).at[1, 1:, 1].set(1),
            "mask": jnp.array([[True, True, True, False], [True, True, False, False]]),
        }

    def test_only_valid_prefix_observations_influence_predictions(self):
        before = eval_aux(self.policy, self.aux, self.batch)
        self.assertEqual(before["prob"].shape, (2, 4, 64))
        self.assertEqual(int(before["count"]), 5)
        self.assertTrue(bool(jnp.all((before["prob"] >= 0) & (before["prob"] <= 1))))
        obs = self.batch["obs"].at[:, :10].set(99.0)
        changed = dict(self.batch, obs=obs, labels=1.0 - self.batch["labels"])
        after = eval_aux(self.policy, self.aux, changed)
        np.testing.assert_allclose(before["prob"], after["prob"], atol=1e-6)

    def test_balanced_horizons_ignore_censored_targets(self):
        # One rare positive logit of -2 and many negatives of 0 on the first
        # horizon. Only negatives on the second. Other horizons are censored.
        logits = jnp.zeros((2, 4, 64)).at[0, 0, 1].set(-2)
        batch = {
            "labels": jnp.zeros_like(logits).at[0, 0, 1].set(1).at[:, 2:, :].set(jnp.nan),
            "mask": jnp.array([[True, True, False, False], [True, False, False, False]]),
        }
        metrics = _metrics(logits, batch)
        expected = (np.logaddexp(0, 2) + 3 * np.log(2)) / 4
        self.assertAlmostEqual(float(metrics["loss"]), expected, places=5)
        brier = (191 * 0.25 + (1 / (1 + np.exp(-2)))**2) / 192
        self.assertAlmostEqual(float(metrics["brier"]), brier, places=5)

    def test_bounded_step_preserves_ppo_optimizer_and_decision_heads(self):
        policy, aux, stats = update_aux(self.policy, self.aux, self.batch, 100.0)
        self.assertTrue(all(np.ndim(v) == 0 for v in stats.values()))
        self.assertTrue(bool(stats["applied"]))
        self.assertGreater(float(stats["grad_norm"]), 0.0)
        self.assertEqual(int(aux.step), 1)
        self.assertEqual(int(policy.step), int(self.policy.step))
        assert_tree_equal(policy.opt_state, self.policy.opt_state)
        diff = jax.tree_util.tree_map(
            lambda a, b: a - b, policy.params["params"], self.policy.params["params"]
        )
        changed = {name for name, sub in diff.items() if float(optax.global_norm(sub)) > 0}
        self.assertEqual(changed, {"Dense_0", "ScannedRNN_0"})
        self.assertLessEqual(float(optax.global_norm(diff)), MAX_SHARED_LR + 1e-6)
        self.assertLess(float(eval_aux(policy, aux, self.batch)["loss"]), float(stats["loss"]))
        restored = serialization.from_bytes(self.aux, serialization.to_bytes(aux))
        assert_tree_equal(aux, restored)

    def test_empty_batch_does_not_advance_existing_moments(self):
        policy, aux, _ = update_aux(self.policy, self.aux, self.batch, 0.0)
        assert_tree_equal(policy, self.policy)
        empty = dict(self.batch, mask=jnp.zeros_like(self.batch["mask"]))
        p2, a2, stats = update_aux(policy, aux, empty, 0.01)
        assert_tree_equal(policy, p2)
        assert_tree_equal(aux, a2)
        self.assertFalse(bool(stats["applied"]))
        for key in ("count", "loss", "brier"):
            self.assertEqual(float(stats[key]), 0.0)


if __name__ == "__main__":
    unittest.main()
