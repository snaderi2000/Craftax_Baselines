import unittest

import jax
import jax.numpy as jnp
import numpy as np

from models.actor_critic import ActorCritic
from transition_contrast import TransitionPairs, initialize_head, loss_metrics, make_batch


class TransitionContrastTest(unittest.TestCase):
    def test_pair_boundaries(self):
        time, env = jnp.indices((20, 4))
        action = (time + env) % 3
        obs = jnp.stack((time, env, action, 0 * time), axis=-1).astype(jnp.float32)
        after = obs.at[..., 0].add(time + 1)
        done = (time == 5) | (time == 12)
        sample = make_batch(obs, after, action, done, jax.random.key(42), 256)
        np.testing.assert_array_equal(sample.valid, 1)
        t1, e1, a1 = np.asarray(sample.obs_a[:, :3], dtype=int).T
        t2, e2, a2 = np.asarray(sample.obs_b[:, :3], dtype=int).T
        np.testing.assert_array_equal(e1, e2)
        np.testing.assert_array_equal(a1, a2)
        np.testing.assert_array_equal(a1, sample.action)
        self.assertTrue(np.all((t2 > t1) & (t2 - t1 <= 8)))
        for end in (5, 12):
            self.assertTrue(np.all((t2 < end) | (t1 > end)))
        np.testing.assert_array_equal(sample.delta_a[:, 0], t1 + 1)
        np.testing.assert_array_equal(sample.delta_b[:, 0], t2 + 1)

    def test_clock_only_and_reset_examples_receive_zero_weight(self):
        time = jnp.arange(8)[:, None]
        obs = jnp.zeros((8, 1, 8))
        actions = jnp.zeros_like(time)
        after = obs.at[..., -2].set(time)
        for terminal in (False, True):
            if terminal:
                after = after.at[..., 0].set(time)
            pairs = make_batch(obs, after, actions, jnp.full_like(time, terminal),
                               jax.random.key(2), 12)
            np.testing.assert_array_equal(pairs.valid, 0)

    def test_policy_features_and_auxiliary_gradients(self):
        key_obs, key_policy, key_head = jax.random.split(jax.random.key(9), 3)
        obs = jax.random.normal(key_obs, (32, 8))
        actor_critic = ActorCritic(3, 16)
        baseline = actor_critic.init(key_policy, obs)
        params = initialize_head(baseline, key_head)
        logits, value = actor_critic.apply(baseline, obs)
        aux_logits, aux_value = actor_critic.apply(params, obs)
        np.testing.assert_array_equal(aux_logits.logits, logits.logits)
        np.testing.assert_array_equal(aux_value, value)
        pairs = TransitionPairs(obs, -obs, jnp.arange(32) % 3,
                                obs[:, :-1], -obs[:, :-1], jnp.ones(32))
        def objective(p):
            return loss_metrics(p, pairs)[0]

        grads = jax.grad(objective)(params)['params']
        for name in ('Dense_0', 'Dense_2', 'Dense_4', 'Dense_6'):
            self.assertGreater(float(jnp.linalg.norm(grads[name]['kernel'])), 0)
        for name in ('Dense_3', 'Dense_7'):
            np.testing.assert_array_equal(grads[name]['kernel'], 0)

        @jax.jit
        def fit(p):
            def step(_, state):
                grad = jax.grad(objective)(state)
                return jax.tree_util.tree_map(lambda w, g: w - 0.2 * g, state, grad)
            return jax.lax.fori_loop(0, 40, step, p)

        before, _ = loss_metrics(params, pairs)
        after, accuracy = loss_metrics(fit(params), pairs)
        self.assertLess(float(after), float(before))
        self.assertGreater(float(accuracy), .9)
        tied = pairs._replace(obs_b=pairs.obs_a)
        self.assertAlmostEqual(float(loss_metrics(params, tied)[1]), .5)
        stationary = pairs._replace(delta_a=jnp.zeros_like(pairs.delta_a, dtype=jnp.float16))
        self.assertTrue(np.isfinite(loss_metrics(params, stationary)).all())
        silenced = pairs._replace(valid=jnp.zeros(32))
        np.testing.assert_array_equal(loss_metrics(params, silenced), (0., 0.))


if __name__ == '__main__':
    unittest.main()
