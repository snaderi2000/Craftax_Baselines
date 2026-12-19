"""CPU smoke tests for native-only factual replay and online/frozen planner agreement."""
import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization

from models import clean_search as cs


def frame(offset):
    # Cover all 17 terrain classes, all 16 occupancy combinations, light and sleep.
    tiles = (jnp.arange(63) + offset) % 17
    mobs = (jnp.arange(63) + offset) % 16
    bits = (mobs[:, None] >> jnp.arange(4)) & 1
    grid = jnp.concatenate((jax.nn.one_hot(tiles, 17), bits), -1)
    player = jnp.concatenate((((jnp.arange(16) + offset) % 10) / 10.,
                              jax.nn.one_hot(offset % 4, 4), jnp.array([.875, 1.])))
    return jnp.concatenate((grid.ravel(), player))


class ToyEnv:
    def reset(self, key, params):
        return frame(0), key

    def step(self, key, state, action, params):
        # Deliberately give identical observations for different hidden states.
        return frame(1), state + 1, jnp.float32(-2), jnp.bool_(True), {}


def examples():
    env = cs.FactualHistory(ToyEnv())
    keys = jnp.array([0, 9])
    _, states = jax.vmap(lambda k: env.reset(k, None))(keys)
    actions = jnp.array([0, 16])
    obs, nxt, rewards, done, info = jax.vmap(
        lambda k, s, a: env.step(k, s, a, None))(keys, states, actions)
    batch = dict(info['world_transition'], action=actions, reward=rewards, done=done)
    return states, batch, nxt, obs


class CleanSearchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.states, cls.batch, cls.nxt, cls.obs = examples()
        cls.history = cs.unpack(cls.batch)
        cls.net = cs.BranchTransformer()
        cls.params = cls.net.init(jax.random.PRNGKey(0), cls.history)

    def test_native_history_and_terminal_successor(self):
        self.assertEqual(self.history.shape, (2, 4, 1345))
        np.testing.assert_array_equal(self.history, self.states.history)
        np.testing.assert_array_equal(self.history[0], self.history[1])
        np.testing.assert_array_equal(self.nxt.history[:, :-1], self.history[:, 1:])
        np.testing.assert_array_equal(self.nxt.history[:, -1], self.obs)
        self.assertNotIn('delta', self.batch)
        self.assertTrue(bool(self.batch['done'].all()))
        np.testing.assert_array_equal(self.batch['player'], self.obs[:, 1323:])
        np.testing.assert_array_equal(self.batch['player'][:, -2:], [[.875, 1.], [.875, 1.]])

    def test_reject_extras(self):
        with self.assertRaises(ValueError):
            cs.unpack(dict(self.batch, delta=jnp.zeros((2, 2))))
        with self.assertRaises(ValueError):
            self.net.apply(self.params, jnp.zeros((2, 4, 1364)))
        with self.assertRaises(ValueError):
            cs.make_branches('oracle', ToyEnv())
        with self.assertRaises(ValueError):
            cs.record_examples()

    def test_action_selection_and_loss(self):
        batch = self.batch
        actions = batch['action']
        full = self.net.apply(self.params, self.history)
        actual = self.net.apply(self.params, self.history, selected_actions=actions)
        self.assertEqual(set(full), set(cs.GROUP_NAMES))
        for field in full:
            np.testing.assert_allclose(actual[field], full[field][jnp.arange(2), actions],
                                       atol=1e-5, rtol=5e-5)
        self.assertEqual(actual['terrain'].shape, (2, 63, 17))
        self.assertEqual(actual['mob'].shape, (2, 63, 16))
        groups = jax.jit(cs.surprise_groups)(actual, batch)
        self.assertEqual(groups.shape, (2, 8))
        self.assertTrue(np.isfinite(groups).all())
        np.testing.assert_allclose(cs.prediction_surprise(actual, batch),
                                   groups.sum(-1), atol=1e-5)
        scalar, by_group = cs.transition_losses(actual, batch)
        np.testing.assert_allclose(scalar, sum(by_group.values()))
        expand = lambda d: {k: v[:, None] for k, v in d.items()}
        np.testing.assert_allclose(scalar, cs.transition_losses(expand(actual), expand(batch))[0])

        def objective(params):
            out = self.net.apply(params, self.history, selected_actions=actions)
            return cs.transition_losses(out, batch)[0]

        loss, grad = jax.jit(jax.value_and_grad(objective))(self.params)
        self.assertTrue(np.isfinite(loss))
        self.assertTrue(all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(grad)))

    def test_perfect_native_prediction(self):
        batch, player = self.batch, self.batch['player']
        logits = lambda ids, n: jax.nn.one_hot(ids, n) * 80.
        exact = dict(terrain=logits(batch['terrain'], 17), mob=logits(batch['mob'], 16),
                     counts=logits(jnp.rint(10 * player[:, :16]).astype(int), 10),
                     facing=player[:, 16:20] * 80., light=player[:, 20],
                     sleep=jnp.full((2,), 80.), reward=batch['reward'], done=jnp.full((2,), 80.))
        obs, reward, done = cs.decode(exact, self.history)
        np.testing.assert_allclose(obs, self.obs)
        np.testing.assert_array_equal(reward, batch['reward'])
        np.testing.assert_array_equal(done, batch['done'])
        np.testing.assert_allclose(cs.surprise_groups(exact, batch), 0., atol=1e-6)
        np.testing.assert_allclose(cs.transition_losses(exact, batch)[0], 0., atol=1e-6)

    def test_frozen_matches_online_and_ignores_hidden_state(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'model.msgpack'
            for v in (1, 2):
                path.write_bytes(serialization.msgpack_serialize(
                    dict(version=v, params=jax.device_get(self.params))))
                if v == 1:
                    with self.assertRaises(ValueError):
                        cs.make_branches('transformer', ToyEnv(), path)
            frozen = cs.make_branches('transformer', ToyEnv(), path)
            expected = cs.decode(self.net.apply(self.params, self.history), self.history)
            actual = frozen(self.states, None)
            self.assertEqual(actual[0].shape, (2, 17, 1345))
            self.assertNotEqual(self.states.env_state[0], self.states.env_state[1])
            for ref, value in zip(expected, actual):
                np.testing.assert_allclose(ref, value, atol=1e-6)
                np.testing.assert_allclose(value[0], value[1], atol=1e-6)


if __name__ == '__main__':
    unittest.main()
