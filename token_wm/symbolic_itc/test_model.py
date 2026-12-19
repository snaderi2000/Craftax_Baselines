import tempfile
import unittest
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .correspondence import decode_grid
from .data import read_episode, sample_windows
from .model import Config, SymbolicWorldModel, imagine, pack_observation, split_observation
from .train import load_model, save_model


def frames(n):
    terrain = jnp.arange(63)[None, :] % 17
    mobs = jnp.zeros((n, 63), dtype=int).at[:, 9].set(9)  # zombie and arrow
    player = jnp.zeros((n, 22)).at[:, 16].set(1).at[:, 12].set(.9)
    return np.asarray(pack_observation(jnp.tile(terrain, (n, 1)), mobs, player))


class SymbolicTest(unittest.TestCase):
    def test_codec_and_boundary(self):
        obs = frames(4)
        np.testing.assert_array_equal(pack_observation(*split_observation(obs)), obs)
        grid = obs[0, :1323].reshape(7, 9, 21)
        np.testing.assert_array_equal(grid[1, 0, 17:], [1, 0, 0, 1])
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'episode.npz'
            actions = np.array([1, 2, 3])
            suffix = np.zeros((4, 19))
            suffix[1:, :17] = np.eye(17)[actions]
            suffix[1:, -2:] = [[1, 0], [0, 0], [0, -1]]
            fields = dict(obs=np.concatenate([obs, suffix], -1), act=actions,
                          reward=np.array([0, 1, -4]))
            np.savez(p, **fields, done=[False, False, True])
            ep = read_episode(p)
            b = sample_windows([ep], 3, 1, np.random.default_rng(0))
            np.testing.assert_array_equal(b['motion'][0], [2, 0, 3])
            np.testing.assert_array_equal(b['reward'][0], [0, 1, -4])
            np.testing.assert_array_equal(b['next_obs'][0], obs[1:])
            np.savez(p, **fields, done=[False, True, False])
            with self.assertRaisesRegex(ValueError, 'episode boundary'):
                read_episode(p)

    def test_itc_can_copy_and_leaves_new_edges_and_terminal_alone(self):
        # The raw argmax is zero everywhere. A previous interior token with
        # nearly as much probability should persist; the boundary is generated.
        h, w = 3, 5
        old = jnp.zeros((2, h*w), dtype=int).at[:, [0, 7]].set(1)
        logits = jnp.tile(jnp.log(jnp.array([.51, .49])), (2, h*w, 1))
        proposal = logits.argmax(-1)
        actual = decode_grid(old, logits, proposal, jnp.array([False, True]), h, w)
        self.assertEqual(int(actual[0, 7]), 1)
        self.assertEqual(int(actual[0, 0]), 0)
        np.testing.assert_array_equal(actual[1], proposal[1])

    def test_no_future_leakage_and_checkpoint_rollout(self):
        obs = jnp.asarray(frames(3))[None]
        act = jnp.array([[0, 1, 2]])
        model = SymbolicWorldModel(Config(width=32, heads=2, layers=1))
        variables = model.init(jax.random.PRNGKey(2), obs, act)
        old = model.apply(variables, obs, act)
        new = model.apply(variables, obs.at[:, 2].set(0), act.at[:, 2].set(16))
        for name in old:
            np.testing.assert_allclose(old[name][:, :2], new[name][:, :2], atol=1e-6)
        self.assertGreater(float(jnp.max(jnp.abs(old['terrain'][:, 2] - new['terrain'][:, 2]))), .01)
        params = variables['params']
        # Force termination to check absorbing rollouts deterministically.
        params['done_head']['kernel'] = jnp.zeros_like(params['done_head']['kernel'])
        params['done_head']['bias'] = jnp.full_like(params['done_head']['bias'], 50)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'model.msgpack'
            save_model(path, model, params, 2)
            loaded, weights, context = load_model(path)
            self.assertEqual(context, 2)
            pred = imagine(loaded, weights, obs[:, :2], act[:, :1], act,
                           jax.random.PRNGKey(3), itc=False, sample=False)
            self.assertTrue(np.asarray(pred['done']).all())
            np.testing.assert_array_equal(pred['obs'][:, 0], pred['obs'][:, -1])
            np.testing.assert_array_equal(pred['reward'][:, 1:], 0)


if __name__ == '__main__':
    unittest.main()
