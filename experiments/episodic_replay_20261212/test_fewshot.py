import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.fewshot import _score, _support, evaluate, main


def _data(events, episodes, contexts):
    x = np.zeros((len(events), 256), np.float32)
    x[:, 0] = np.where(np.asarray(events) == 3, 1, -1)
    return dict(x=x, short=np.zeros_like(x), event=np.asarray(events),
                episode=np.asarray(episodes), context=np.asarray(contexts))


class FewShotTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        # Family 3 has 8 positive episodes with 2 positive rows and 1 distractor
        # in each. Family 4 has just 2 positive episodes.
        self.train = _data([3, 3, -1] * 8 + [4, 4] + [-1] * 6,
                           np.repeat(np.arange(16), [3] * 8 + [1] * 8),
                           [5] * 24 + [6] * 8)
        self.test = _data([3, -1, 3, 4, 3, -1], np.arange(16, 22), [5, 5, 6, 6, 7, 7])
        np.savez(self.root / "train.npz", **self.train)
        np.savez(self.root / "test.npz", **self.test)

    def test_negative_with_event_between_anchors_is_excluded(self):
        hidden = np.zeros(len(self.train['episode']),np.uint64)
        hidden[-1] = 1 << 3
        np.savez(self.root / "train.npz", **self.train, episode_events=hidden)
        report = evaluate(self.root)["families"]["3"]
        self.assertEqual(report["negative_episodes"],7)
        self.assertIn("unavailable",report)

    def test_distinct_episode_support_excludes_all_successful_episodes(self):
        episode = self.train["episode"]
        positive = self.train["event"] == 3
        pos, neg = _support(episode, positive, 4, 8, 5, 0, 3)
        self.assertTrue(positive[pos].all())
        for p, n in zip(pos, neg):
            self.assertEqual(len(np.unique(episode[p])), 4)
            np.testing.assert_array_equal(np.sort(episode[n]), np.arange(8, 16))

    def test_cli_reports_matched_shots_and_familiar_context_transfer(self):
        out = self.root / "results" / "fewshot.json"
        main(["--data", str(self.root), "--out", str(out)])
        report = json.loads(out.read_text())
        family = report["families"]["3"]
        self.assertEqual(family["transfer_rows"], 2)  # context 6 only
        self.assertEqual(family["transfer_positive"], 1)
        self.assertEqual(list(family["shots"]), ["1", "2", "4", "8"])
        for shot in family["shots"].values():
            self.assertEqual(shot["all"]["x"]["auroc"], 1)
            self.assertEqual(shot["all"]["short"]["auroc"], 0.5)
            self.assertEqual(shot["transfer"]["x_minus_short"]["ap"], 0.5)
        self.assertEqual(report["families"]["4"]["insufficient_positive_episodes"], [4, 8])
        self.assertEqual(report["macro"]["all"]["1"]["available"]["families"], 2)
        self.assertEqual(report["macro"]["all"]["1"]["matched"]["families"], 1)
        self.assertEqual(report["macro"]["all"]["8"]["available"]["families"], 1)

    def test_unavailable_negatives_are_not_replaced(self):
        report = evaluate(self.root, negatives=9, repeats=1, steps=1)
        self.assertIn("negative", report["families"]["3"]["unavailable"])
        self.assertFalse(report["families"]["3"]["shots"])

    def test_train_test_overlap_is_rejected(self):
        self.test["episode"][0] = 1
        np.savez(self.root / "test.npz", **self.test)
        with self.assertRaisesRegex(ValueError, "overlap"):
            evaluate(self.root)

    def test_rank_metrics_respect_ties(self):
        y = np.array([True, False, False, False])
        np.testing.assert_allclose(_score(y, np.zeros(4)), [0.5, 0.25, 0.25])
        np.testing.assert_allclose(_score(y, np.array([0., 1., 0., -1.]))[:2], [0.5, 1/3])


if __name__ == "__main__":
    unittest.main()
