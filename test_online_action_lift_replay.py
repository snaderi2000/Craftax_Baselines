import unittest
import numpy as np

from experiments.online_action_lift_replay import (
    ActionLiftZipfReplay,
    DONE_COORD,
    MOB_OFFSET,
    PLAYER_OFFSET,
    REWARD_COORD,
    TERRAIN_CLASSES,
)


def _empty_rollout(steps, lanes, action=5):
    return dict(
        action=np.full((steps, lanes), action, dtype=np.uint8),
        root_terrain=np.full((steps, lanes, 4, 63), 2, dtype=np.uint8),
        root_mob=np.zeros((steps, lanes, 4, 63), dtype=np.uint8),
        root_player=np.zeros((steps, lanes, 4, 41), dtype=np.float32),
        terrain=np.full((steps, lanes, 63), 2, dtype=np.uint8),
        mob=np.zeros((steps, lanes, 63), dtype=np.uint8),
        player=np.zeros((steps, lanes, 22), dtype=np.float32),
        delta=np.zeros((steps, lanes, 2), dtype=np.int8),
        reward=np.zeros((steps, lanes), dtype=np.float32),
        done=np.zeros((steps, lanes), dtype=bool),
    )


class TestActionLiftZipfReplay(unittest.TestCase):
    def test_filters_background_mobs_keeps_causal_and_merges_twins(self):
        rng = np.random.default_rng(7)
        replay = ActionLiftZipfReplay(rollouts=4, lanes=32, seed=11)
        # 4 rollouts of 16x32 = 512 transitions each, mixed stationary actions (0, 5, 6, 13, 15, 16)
        actions_pool = np.array([0, 5, 6, 13, 15, 16], dtype=np.uint8)
        for r in range(4):
            ro = _empty_rollout(16, 32)
            ro['action'] = rng.choice(actions_pool, size=(16, 32))
            # Background random mob flips across ALL actions and ALL 63 cells
            mob_mask = rng.random((16, 32, 63)) < 0.05
            ro['mob'] = np.where(mob_mask, 1, 0).astype(np.uint8)
            # Causal mechanic 1: action 5 mines cell 30 from tile 10 -> tile 7 AND gives player[4] +0.1
            mine_mask = (ro['action'] == 5) & (rng.random((16, 32)) < 0.3)
            ro['root_terrain'][:, :, -1, 30] = np.where(mine_mask, 10, 2)
            ro['terrain'][:, :, 30] = np.where(mine_mask, 7, 2)
            ro['player'][:, :, 4] = np.where(mine_mask, 0.1, 0.0)
            # Also add near-miss attempts where action 5 faces tile 10 at cell 30 and fails
            miss_mask = (ro['action'] == 5) & ~mine_mask & (rng.random((16, 32)) < 0.3)
            ro['root_terrain'][:, :, -1, 30] = np.where(miss_mask, 10, ro['root_terrain'][:, :, -1, 30])
            ro['terrain'][:, :, 30] = np.where(miss_mask, 10, ro['terrain'][:, :, 30])
            # Causal mechanic 2: action 16 (uint8 edge case) crafts player[11] +0.1 and consumes player[3] -0.1
            craft_mask = (ro['action'] == 16) & (rng.random((16, 32)) < 0.25)
            ro['root_player'][:, :, -1, 3] = np.where(craft_mask, 0.1, 0.0)
            ro['player'][:, :, 11] = np.where(craft_mask, 0.1, 0.0)
            # Terminal death on action 6 (SLEEP)
            death_mask = (ro['action'] == 6) & (rng.random((16, 32)) < 0.15)
            ro['done'] = death_mask
            ro['reward'] = np.where(death_mask, -4.0, 0.0).astype(np.float32)
            replay.add(ro)

        batch, pairs, pair_folders = replay.sample(128, 2)
        self.assertGreater(pairs, 0)
        self.assertEqual(batch['action'].shape, (2, 128))
        # Background mob flips should be completely filtered out
        self.assertEqual(replay.last_stats['zipf_mob_folders'], 0)
        # Twins (e.g. cell 30 tile 10->7 + player[4]+1; craft iron-1 + sword+1) should be merged
        self.assertGreater(replay.last_stats['zipf_merged_twins'], 0)
        # Causal player/reward/done folders should be active
        active_acts = {fk[0] for fk in replay.active_folders}
        self.assertIn(5, active_acts)
        self.assertIn(16, active_acts)
        self.assertIn(6, active_acts)

    def test_persistent_reservoir_survives_ring_eviction(self):
        rng = np.random.default_rng(19)
        replay = ActionLiftZipfReplay(rollouts=2, lanes=16, seed=23, min_effect_episodes=2)
        # Rollout 0 & 1: rare event on action 13 -> player[8] +0.1 (happens in 4 distinct episodes)
        for r in range(2):
            ro = _empty_rollout(16, 16)
            ro['action'] = rng.choice(np.array([0, 5, 13], dtype=np.uint8), size=(16, 16))
            # Make 2 lanes succeed on action 13
            ro['action'][0, 2 * r] = 13
            ro['action'][0, 2 * r + 1] = 13
            ro['player'][0, 2 * r, 8] = 0.1
            ro['player'][0, 2 * r + 1, 8] = 0.1
            ro['done'][-1, :] = True  # advance episodes cleanly
            replay.add(ro)

        rare_fk = (13, PLAYER_OFFSET + 8, 1)
        self.assertIn(rare_fk, replay.reservoir)

        # Push 4 more rollouts WITHOUT any player[8] change -> evicted from 2-rollout ring!
        for _ in range(4):
            ro = _empty_rollout(16, 16)
            ro['action'] = rng.choice(np.array([0, 5, 13], dtype=np.uint8), size=(16, 16))
            ro['done'][-1, :] = True
            replay.add(ro)

        # Confirm rare_fk is no longer in live ring, yet still sampled via reservoir!
        in_ring = any(rare_fk in ix.groups for _, ix in replay.blocks)
        self.assertFalse(in_ring)
        batch, pairs, pair_folders = replay.sample(128, 4)
        self.assertGreater(pairs, 0)
        self.assertGreater(replay.last_stats['zipf_reservoir_draws'], 0)
        # Check that paired positives from rare_fk actually have player[8] == 0.1 and negatives have 0.0
        for u, j, fk in pair_folders:
            if fk == rare_fk:
                self.assertAlmostEqual(float(batch['player'][u, 2 * j, 8]), 0.1, places=5)
                self.assertAlmostEqual(float(batch['player'][u, 2 * j + 1, 8]), 0.0, places=5)

    def test_near_miss_prefers_exact_cell_match_and_excludes_same_episode(self):
        replay = ActionLiftZipfReplay(
            rollouts=2, lanes=8, seed=31, min_effect_episodes=2, min_action_lift=2.0, min_action_z=1.5
        )
        # Create rollouts where action 5 mines cell 22 (tile 10 -> 7) in lanes 0,1,2,3
        # Lane 4 has tile 10 at cell 22 and FAILS (ideal near-miss!)
        # Lanes 5,6,7 have tile 2 at cell 22 and FAIL (farther misses)
        for _ in range(2):
            ro = _empty_rollout(8, 8, action=0)
            ro['action'][:, :4] = 5
            ro['action'][0, 4:8] = 5
            ro['root_terrain'][:, :4, -1, 22] = 10
            ro['terrain'][:, :4, 22] = 7
            # Near miss on lane 4 step 0: same tile 10 at cell 22, does NOT change
            ro['root_terrain'][0, 4, -1, 22] = 10
            ro['terrain'][0, 4, 22] = 10
            replay.add(ro)

        batch, pairs, pair_folders = replay.sample(64, 2)
        self.assertGreater(pairs, 0)
        cell22_fk_minus = (5, 22 * TERRAIN_CLASSES + 10, -1)
        cell22_fk_plus = (5, 22 * TERRAIN_CLASSES + 7, 1)
        found = 0
        for u, j, fk in pair_folders:
            if fk in (cell22_fk_minus, cell22_fk_plus):
                found += 1
                # Negative partner MUST have tile 10 at cell 22 before acting and still 10 after!
                self.assertEqual(int(batch['root_terrain'][u, 2 * j + 1, -1, 22]), 10)
                self.assertEqual(int(batch['terrain'][u, 2 * j + 1, 22]), 10)
        self.assertGreater(found, 0)

    def test_learning_progress_updates_weights(self):
        replay = ActionLiftZipfReplay(rollouts=2, lanes=8, seed=5, lp_warmup_draws=2)
        fk_improving = (5, PLAYER_OFFSET + 4, 1)
        fk_flat = (5, PLAYER_OFFSET + 0, 1)
        # Simulate falling loss for fk_improving and flat high loss for fk_flat
        for step in range(15):
            losses = np.zeros((1, 16), dtype=np.float32)
            losses[0, 0:2] = max(0.1, 3.0 - 0.2 * step)  # improving
            losses[0, 2:4] = 3.0                         # flat noise
            replay.update_losses([(0, 0, fk_improving), (0, 1, fk_flat)], losses)
        lp_imp = max(0.0, replay.lp_slow[fk_improving] - replay.lp_fast[fk_improving])
        lp_flt = max(0.0, replay.lp_slow[fk_flat] - replay.lp_fast[fk_flat])
        self.assertGreater(lp_imp, 0.2)
        self.assertLess(lp_flt, 1e-6)


if __name__ == '__main__':
    unittest.main()
