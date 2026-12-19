import unittest
import numpy as np
import jax
import jax.numpy as jnp
from experiments.online_branch_replay import FactualHistory, Replay, RolloutIndex
from wrappers import AutoResetEnvWrapper


def attempts():
    # Four identical facing-relative successes, a near miss, a partial change,
    # a success with an extra effect, and a movement with the same tile change.
    directions = np.array([0,1,2,3,2,2,2,2])
    front = np.array([30,32,22,40,22,22,22,22])
    rows = np.arange(8)
    before = np.zeros((8,4,63), np.uint8)
    before[rows,-1,front] = 9
    after = before[:,-1].copy()
    after[rows,front] = 2
    after[4,front[4]] = 9
    root = np.zeros((8,4,41),np.float32)
    root[rows,-1,16+directions] = 1
    player = root[:,-1,:22].copy()
    player[[0,1,2,3,6,7],4] = .1
    player[6,0] = .1
    return dict(action=np.array([5]*7+[3]), root_terrain=before, terrain=after,
                root_player=root, player=player, delta=np.zeros((8,2),int),
                done=np.zeros(8,bool), sample_id=rows)


class OutcomePairs(unittest.TestCase):
    def test_terminal_target_precedes_reset(self):
        class TwoStep:
            def reset(self, key, params):
                return jnp.zeros(1364), jnp.int32(0)

            def step(self, key, state, action, params):
                tick = state + 1
                obs = jnp.zeros(1364).at[1323].set(tick / 10.)
                return obs, tick, tick.astype(float), tick == 2, {}

        env = AutoResetEnvWrapper(FactualHistory(TwoStep()))
        key = jax.random.PRNGKey(0)
        _, state = env.reset(key, None)
        _, state, _, _, _ = env.step(key, state, 5, None)
        obs, state, _, done, info = env.step(key, state, 5, None)
        self.assertTrue(done)
        self.assertEqual(float(obs[1323]), 0.)
        self.assertAlmostEqual(float(info['world_transition']['player'][0]), .2)
        self.assertAlmostEqual(float(info['world_transition']['root_player'][-1,0]), .1)
        self.assertTrue((state.history[:,1323] == 0).all())

    def test_geometry_and_attribution(self):
        block = attempts()
        ix = RolloutIndex(block,np.arange(8))
        key = (5, ((1,9,2),(13,1)))
        self.assertEqual(ix.groups[key], [0,1,2,3])
        self.assertTrue(ix.effects[0] <= ix.effects[6])
        self.assertFalse(ix.effects[0] <= ix.effects[5])
        self.assertNotIn(7,ix.effects)

    def test_large_action_tile_keys(self):
        block = attempts()
        for action in (15, 16):
            block['action'] = np.full(8, action, np.uint8)
            replay = Replay(2, 8, 42, True)
            replay.add({k: v[None] for k, v in block.items()})
            self.assertIn(action * 17 + 9, replay.blocks[0][1].attempts)
            self.assertEqual(replay.sample(128, 1)[1], 16)

    def test_rare_effect_seen_once(self):
        # Row 0 is the only success. Row 4 is a matched attempt without the effect.
        block = {k: v[[0, 4]] for k, v in attempts().items()}
        different_episodes = {k: v[None] for k, v in block.items()}
        historical = Replay(8, 2, 42, True)
        historical.add(different_episodes)
        self.assertEqual(historical.sample(8, 1)[1], 0)

        replay = Replay(8, 2, 42, True, min_effect_episodes=1)
        replay.add(different_episodes)
        sampled, pairs = replay.sample(8, 1)
        self.assertEqual(pairs, 1)
        np.testing.assert_array_equal(sampled['sample_id'][0, :2], [0, 4])

        same_episode = {k: v[:, None] for k, v in block.items()}
        replay = Replay(8, 1, 42, True, min_effect_episodes=1)
        replay.add(same_episode)
        self.assertEqual(replay.sample(8, 1)[1], 0)

    def test_pairs_and_fallback(self):
        block = attempts()
        data = {k:v[None] for k,v in block.items()}
        replay = Replay(2,8,42,True)
        replay.add(data)
        batch, pairs = replay.sample(128,1)
        self.assertEqual(pairs,16)
        values = batch['sample_id'][0,:32].reshape(-1,2)
        self.assertTrue(np.isin(values[:,0],[0,1,2,3]).all())
        self.assertTrue(np.isin(values[:,1],[4,5]).all())
        replay = Replay(2,8,42,True)
        data['action'][:] = 1
        data['done'][0,0] = True
        replay.add(data)
        replay.add(data)
        self.assertEqual(replay.blocks[0][1].episodes[0],0)
        self.assertEqual(replay.blocks[1][1].episodes[0],8)
        self.assertEqual(replay.sample(128,1)[1],0)


if __name__ == '__main__':
    unittest.main()
