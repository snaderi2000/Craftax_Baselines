"""NumPy-only replay tests. Run with python -m unittest test_episodic_memory."""

import unittest

import numpy as np

from experiments.episodic_memory import FRAMES, H, LAGS, SIZE, Practice, Ring, lanes, pack


class MockEncoder:
    """Only read the current frame for context and factual target for outcome."""

    def transform(self, block):
        self.metadata = {k: block[k].copy() for k in ('tick', 'lane', 'prev_reward')}
        return dict(context=block['root_player'][..., -1, 2].astype(np.int32),
                    event=block['player'][..., 2].astype(np.int32),
                    salience=block['player'][..., 3])


def block(t, b=1, start=0):
    shape = (t, b)
    data = dict(action=np.zeros(shape, np.int32), done=np.zeros(shape, bool),
                reward=np.zeros(shape, np.float32))
    for key, size, dtype in (('terrain', 63, np.uint8), ('mob', 63, np.uint8),
                             ('player', 22, np.float32)):
        data[key] = np.zeros((*shape, size), dtype)
        data['root_' + key] = np.zeros((*shape, 4, size), dtype)
    # The frame sent to the predictor should contain this time and lane.
    # Earlier history slots and the successor are deliberately distinguishable.
    root = data['root_player']
    root[..., :-1, :] = -999
    root[..., -1, 0] = np.arange(start, start + t)[:, None]
    root[..., -1, 1] = np.arange(b)
    data['player'][..., 0] = root[..., -1, 0] + 1
    data['player'][..., 2] = -1
    data['player'][..., 3] = 1
    return data


def mark(data, t, b, code, salience=1.):
    data['player'][t, b, 2] = code
    data['player'][t, b, 3] = salience


class RingTest(unittest.TestCase):
    def test_wrap_offsets_and_reset_metadata(self):
        encoder = MockEncoder()
        ring = Ring(encoder, offset=17)
        a = block(SIZE, 2)
        a['reward'][-1] = [2., 4.]
        a['done'][-1, 1] = True
        ring.push(a)
        b = block(9, 2, SIZE)
        b['reward'][0] = [3., 5.]
        b['done'][0, 0] = True
        ring.push(b)
        np.testing.assert_array_equal(encoder.metadata['prev_reward'][:2], [[2, 0], [0, 5]])
        np.testing.assert_array_equal(encoder.metadata['tick'][:, 1], np.arange(SIZE, SIZE + 9))
        np.testing.assert_array_equal(encoder.metadata['lane'][0], [17, 18])
        self.assertEqual(ring.first(SIZE, 0), 9)
        self.assertEqual(ring.first(SIZE, 1), SIZE)
        for invalid in (8, SIZE + 9):
            with self.assertRaises(IndexError):
                ring.first(invalid, 0)
        with self.assertRaises(ValueError):
            ring.example(8, 0, 10)
        with self.assertRaises(ValueError):
            ring.example(SIZE - 1, 1, SIZE)
        frames, reset = ring.prefix(SIZE + 2, 1)
        np.testing.assert_array_equal(np.flatnonzero(reset), [29])
        stamps = frames['root_player'][:, 0]
        np.testing.assert_array_equal(stamps[:-2], SIZE)
        np.testing.assert_array_equal(stamps[-2:], [SIZE + 1, SIZE + 2])

    def test_horizon_edges_and_censoring(self):
        ring = Ring(MockEncoder())
        t = 32
        data = block(t + 1025)
        for code, dt in enumerate((-1, 0, 15, 16, 63, 64, 255, 256, 1023, 1024)):
            mark(data, t + dt, 0, code)
        ring.push(data)
        full = ring.example(t, 0, t + 1024)
        self.assertTrue(full['mask'].all())
        for i, h in enumerate(H):
            expected = np.arange(1, 2 * i + 3)
            np.testing.assert_array_equal(np.flatnonzero(full['labels'][i]), expected)
            partial = ring.example(t, 0, t + h - 2)
            np.testing.assert_array_equal(partial['mask'], np.arange(4) < i)
            self.assertFalse(partial['labels'][i:].any())

    def test_short_terminal_and_eligible_near_miss(self):
        data = block(52, 5)
        mark(data, 47, 0, 63)
        mark(data, 34, 1, 63)  # Also a success inside the time window.
        data['done'][38, 2] = True  # This lane reset during the follow-up.
        mark(data, 38, 2, 6)
        data['root_player'][32, 3, -1, 2] = 9  # Different pre-action context.
        mark(data, 39, 4, 13)  # Same context with a different outcome.
        ring = Ring(MockEncoder())
        ring.push(lanes(data, 0, 4))
        self.assertIsNone(ring.near_miss(32, 0, 47, 63))
        # A known terminal closes the episode. An unfinished fragment does not.
        self.assertFalse(ring.example(32, 2, 37)['mask'].any())
        terminal = ring.example(32, 2, 38)
        self.assertTrue(terminal['mask'].all())
        self.assertTrue(terminal['labels'][:, 6].all())
        ring = Ring(MockEncoder())
        ring.push(data)
        miss = ring.near_miss(32, 0, 47, 63)
        np.testing.assert_array_equal(miss['root_player'][:, 1], 4)
        np.testing.assert_array_equal(miss['mask'], [True, False, False, False])
        np.testing.assert_array_equal(np.flatnonzero(miss['labels'][0]), [13])

    def test_sparse_prefix_has_long_gap_but_no_decision_or_future_leakage(self):
        data = block(1150)
        mark(data, 17, 0, 7)
        mark(data, 805, 0, 8)
        t = 1100
        ring = Ring(MockEncoder())
        ring.push(data)
        original = ring.example(t, 0, t + 15)
        stamps = original['root_player'][:, 0]
        for tick in (17, 805):
            self.assertTrue(tick in stamps or tick + 1 in stamps)
        self.assertTrue((np.diff(stamps) > 0).all())
        self.assertEqual(stamps[-1], t)
        chronological, _ = ring.prefix(t, 0, sparse=False)
        np.testing.assert_array_equal(chronological['root_player'][:, 0], np.arange(t - 31, t + 1))
        data['action'][t:] = 16
        data['player'][t:] = 1
        data['reward'][t:] = 1
        for k in FRAMES:
            data[k][t+1:] = 2
        altered = Ring(MockEncoder())
        altered.push(data)
        changed = altered.example(t, 0, t + 15)
        for key in (*FRAMES, 'reset', 'context', 'mask'):
            np.testing.assert_array_equal(original[key], changed[key])
        self.assertFalse(np.array_equal(original['labels'], changed['labels']))

    def test_shuffle_preserves_masks_context_and_singletons(self):
        data = block(70, 5)
        data['root_player'][0, 2, -1, 2] = 3
        for b in range(5):
            mark(data, 1, b, b)
        ring = Ring(MockEncoder())
        ring.push(data)
        examples = [ring.example(0, b, end) for b, end in enumerate((15, 15, 15, 63, 9))]
        original, _ = pack(examples)
        shuffled, count = pack(examples, shuffle=True, seed=21)
        self.assertEqual(count, 2)
        for key in ('obs', 'mask', 'reset'):
            np.testing.assert_array_equal(original[key], shuffled[key])
        self.assertEqual(shuffled['obs'].shape, (5, 32, 1345))
        np.testing.assert_array_equal(shuffled['labels'], original['labels'][[1, 0, 2, 3, 4]])


class PracticeTest(unittest.TestCase):
    def test_contrast_uses_real_match_or_keeps_positive(self):
        for reset_between in (True, False):
            data = block(32, 2)
            mark(data, 31, 0, 9)
            data['done'][23, 1] = reset_between
            practice = Practice(MockEncoder(), 'contrast', 7)
            practice.ring.push(data)
            _, _, _, _, examples, matches = practice.capture(31, 0, 9)
            self.assertEqual(len(examples), 1)
            self.assertEqual(matches, int(not reset_between))
            ex = examples[0]
            np.testing.assert_array_equal(ex['mask'], [True, False, False, False])
            self.assertEqual(ex['labels'][0, 9], float(reset_between))
            self.assertEqual(ex['root_player'][-1, 1], int(not reset_between))

    def test_heldout_lanes_and_unique_episode_counts(self):
        practice = Practice(MockEncoder(), 'protected', 11)
        data = block(12, 10)
        mark(data, slice(None), slice(0, 8), 61, 4.)
        for t in (1, 2, 5, 7):
            mark(data, t, 8, 4)
        data['done'][2, 8] = True
        mark(data, 1, 9, 4)
        (rows, mask), aux, stats, origins = practice.advance(data)
        self.assertIsNone(aux)
        self.assertEqual(stats['proposals'], 5)
        self.assertEqual(stats['new_episode_events'], 3)
        self.assertEqual(stats['admissions'], 1)
        self.assertEqual(stats['unreserved'], 2)
        self.assertEqual(practice.seen[61], 0)
        self.assertEqual(practice.seen[4], 3)
        self.assertEqual(practice.first_seen[4], 1)
        self.assertEqual(len(origins), 1)
        self.assertEqual(rows['root_player'][mask][0, -1, 1], origins[0][2] + 8)
        again = block(12, 10, start=12)
        mark(again, 0, 8, 4)
        self.assertEqual(practice.advance(again)[2]['new_episode_events'], 0)

    def test_linked_vs_contiguous_captures(self):
        data = block(1110)
        mark(data, 17, 0, 7)
        mark(data, 1090, 0, 12)
        for arm in ('chain', 'window'):
            practice = Practice(MockEncoder(), arm, 3)
            practice.ring.push(data)
            _, _, times, rows, examples, _ = practice.capture(1090, 0, 12)
            self.assertEqual(len(times), 8)
            self.assertEqual(len(examples), 4)
            self.assertEqual(times[-1], 1090)
            self.assertTrue((np.diff(times) > 0).all())
            np.testing.assert_array_equal(rows['root_player'][:, -1, 0], times)
            self.assertEqual(times[0], 17 if arm == 'chain' else 1083)
            for i, h in enumerate(H):
                self.assertEqual(examples[i]['root_player'][-1, 0], 1090 - h + 1)
                self.assertEqual(examples[i]['labels'][i, 12], 1)

    def test_reserved_rows_survive_overwrite(self):
        practice = Practice(MockEncoder(), 'chain', 4)
        uses = []
        for u in range(65):
            data = block(64, 9, start=64 * u)
            if u == 0:
                mark(data, 63, 8, 5)
            (rows, mask), aux, stats, origins = practice.advance(data)
            if u not in LAGS:
                self.assertEqual(stats['clips'], 0)
                self.assertIsNone(aux)
                continue
            self.assertEqual(stats['reserved_rows'], 8)
            self.assertEqual(stats['raw_slots'], 120)
            self.assertEqual(stats['aux_prefixes'], 2)
            self.assertFalse(aux['mask'][2:].any())
            self.assertEqual(stats['pending'], 3 - len(uses))
            stamps = rows['root_player'][mask][:, -1, 0]
            np.testing.assert_array_equal(stamps, [t for _, t, _ in origins])
            self.assertEqual(stamps[-1], 63)
            uses.append((stamps, aux['obs'][:2].copy()))
        with self.assertRaises(IndexError):
            practice.ring.first(63, 0)
        self.assertEqual(len(uses), 4)
        for stamps, observations in uses[1:]:
            np.testing.assert_array_equal(stamps, uses[0][0])
            np.testing.assert_array_equal(observations, uses[0][1])
        self.assertEqual(practice.summary()['scheduled_uses'][5], 4)
        self.assertEqual(practice.summary()['outstanding'], 0)

    def test_saturated_admissions_stay_bounded(self):
        practice = Practice(MockEncoder(), 'protected', 10)
        for u in range(65):
            data = block(1, 13, start=u)
            mark(data, 0, slice(8, None), np.arange(5))
            data['done'][:] = True
            (_, mask), _, stats, _ = practice.advance(data)
            self.assertEqual(stats['admissions'], 4)
            self.assertEqual(stats['clips'], 4 * sum(lag <= u for lag in LAGS))
            self.assertEqual(mask.sum(), stats['clips'])
            self.assertLessEqual(stats['pending'], 4 * sum(LAGS))
        self.assertEqual(stats['pending'], 4 * sum(LAGS))
        np.testing.assert_array_equal(mask.sum(-1), 4)


if __name__ == '__main__':
    unittest.main()
