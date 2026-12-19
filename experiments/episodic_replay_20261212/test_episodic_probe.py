"""CPU checks of matched sparse intervention budgets, scoring and PPO gradients."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from models import episodic_probe as probe
from models.clean_search import ACTIONS, CELLS, OBS_SIZE, PLAYER_SIZE, _grid


class ProbeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = probe.initialize(jax.random.PRNGKey(38))

    def test_rotating_budget_and_holdout(self):
        for n in (9, 16, 136, 256):
            run = jax.jit(jax.vmap(lambda step: probe.schedule(n, step)))
            lanes, active = map(np.asarray, run(jnp.arange(128)))
            self.assertEqual(active[:64].sum(), 64 * (n - 8) // 128)
            self.assertLess(active.sum() / (128 * n), 0.01)
            np.testing.assert_array_equal(lanes[active], np.arange(8, n))
        with self.assertRaises(ValueError):
            probe.schedule(8, 0)

    def test_fit_ignores_holdout_and_learns_noisy_outcome(self):
        t, b = 16, 40
        terrain = mob = jnp.zeros((t, b, CELLS), jnp.uint8)
        player = jnp.zeros((t, b, PLAYER_SIZE))
        obs = jnp.concatenate((_grid(terrain, mob), player), -1)
        factual = dict(terrain=terrain, mob=mob, player=player,
                       action=jnp.zeros((t, b), jnp.int32),
                       reward=jnp.ones((t, b)).at[::2].set(-1.),
                       done=jnp.zeros((t, b), bool))
        key = jax.random.PRNGKey(39)
        fit = jax.jit(probe.fit)
        result = fit(self.state, obs, factual, key)
        changed = {k: v.at[:, :8].set(jnp.ones_like(v[:, :8])) for k, v in factual.items()}
        other = fit(self.state, obs.at[:, :8].multiply(-1.), changed, key)
        np.testing.assert_array_equal(other.counts, result.counts)
        self.assertGreater(float(result.counts[..., 0].sum()), 0.)
        self.assertEqual(float(result.counts[:, :, 1:, :].sum()), 0.)
        # Equal positive and negative outcomes in every sampled lane.
        np.testing.assert_array_equal(result.counts[..., -3] * 2, result.counts[..., 0])
        score = probe.disagreement(result, obs[0, :1])[0]
        self.assertLess(float(score[0]), float(score[1:].min()))

    def test_matched_draws_and_outcome_disagreement(self):
        b = 256
        obs = jnp.zeros((b, OBS_SIZE))
        action = jnp.arange(b, dtype=jnp.int32) % ACTIONS
        prior = jnp.full_like(self.state.prior, 0.5)
        prior = prior.at[:2, :, 13, :].set(0.1).at[2:, :, 13, :].set(0.9)
        state = self.state._replace(prior=prior)
        score = probe.disagreement(state, obs[:1])[0]
        expected = np.zeros(ACTIONS)
        expected[13] = np.log(2) + 0.1 * np.log(0.1) + 0.9 * np.log(0.9)
        np.testing.assert_allclose(score, expected, atol=1e-6)
        run = jax.jit(probe.intervene, static_argnums=(5,))
        key = jax.random.PRNGKey(23)
        for mode in ('disagreement', 'random'):
            result, info = run(state, obs, action, 1, key, mode)
            mask = info['probe_mask']
            np.testing.assert_array_equal(jnp.where(mask)[0], [9, 10])
            np.testing.assert_array_equal(result[~mask], action[~mask])
            logits = info['probe_logits'][mask]
            if mode == 'random':
                np.testing.assert_array_equal(logits, jnp.zeros_like(logits))
            else:
                self.assertGreater(float(jax.nn.softmax(logits)[0, 13]), 0.99)
            np.testing.assert_array_equal(result[mask], jax.random.categorical(key, logits))

    def test_probe_gradient_is_critic_only(self):
        import distrax
        from ppo_rnn_og import Transition, _with_probes, recurrent_ppo_loss

        class Network:
            def apply(self, params, carry, inputs):
                logits, values = params
                return carry, distrax.Categorical(logits=logits), values

        network = Network()
        logits = jnp.zeros((1, 3, ACTIONS))
        value = jnp.zeros((1, 3))
        action = jnp.array([[0, 1, 2]])
        info = dict(planner_bonus=logits, probe_mask=jnp.array([[False, True, False]]),
                    probe_logits=logits.at[0, 1, 1].set(1.))
        pi = _with_probes(distrax.Categorical(logits=logits), info)
        old = pi.log_prob(action)
        self.assertAlmostEqual(float(old[0, 1]), 1. - np.log(np.e + ACTIONS - 1), places=5)
        batch = Transition(value.astype(bool), action, value, value, old, logits, info)
        config = dict(BRANCH_SEARCH='transformer', EPISODIC_PROBE='random',
                      CLIP_EPS=0.2, VF_COEF=0.5, ENT_COEF=0.01)

        def loss(params, gae):
            return recurrent_ppo_loss(params, network, None, batch, gae,
                                      jnp.ones_like(value), config)[0]

        grad = jax.jit(jax.grad(loss))
        actor, critic = grad((logits, value), jnp.array([[-1., 1e6, 1.]]))
        other, _ = grad((logits, value), jnp.array([[-1., -1e6, 1.]]))
        np.testing.assert_array_equal(actor, other)
        self.assertTrue(bool(jnp.all(actor[0, 1] == 0.)))
        self.assertNotEqual(float(actor[0, 0, 0]), 0.)
        self.assertNotEqual(float(critic[0, 1]), 0.)


if __name__ == '__main__':
    unittest.main()
