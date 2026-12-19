from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import unittest
import study
from report_episodic import paired


class StudyTest(unittest.TestCase):
    def test_block_busy_predecessor_before_gpu_or_output(self):
        with TemporaryDirectory() as td:
            path=Path(td)
            args=SimpleNamespace(stage='record',arm='raw',seed=190,gpu=2,root=path,no_reward_trigger=False)
            with patch.object(study,'RUNS',path), patch.object(study.subprocess,'run') as run:
                with self.assertRaisesRegex(RuntimeError,'Predecessor'):
                    study.run(args)
                run.assert_not_called()
            self.assertEqual(list(path.iterdir()),[])

    def test_no_review_no_launch(self):
        args=SimpleNamespace(stage='train',arm='chain',offline_reviewed=False)
        with self.assertRaisesRegex(RuntimeError,'Review'):
            study.prerequisites(args,'test')

    def test_seed_pairing_and_fixed_budget(self):
        with TemporaryDirectory() as td:
            path=Path(td)
            for arm in study.ARMS:
                args=SimpleNamespace(stage='train',arm=arm,seed=193,root=path,no_reward_trigger=False)
                cmd=study.command(args,study.target(args,'train'))
                for name,expected in [('--episodic',arm),('--updates','12207'),
                                      ('--episodes','1024'),('--eval-seed','2026121223')]:
                    self.assertEqual(cmd[cmd.index(name)+1],expected)
                self.assertEqual(study.target(args,'offline'),path/'offline'/'seed-190'/'raw')

    def test_same_world_contrasts(self):
        a={1:True,2:False,3:True,4:True}
        b={1:False,2:True,3:False,4:True}
        self.assertEqual(paired(a,b),dict(gains=2,losses=1,delta_pp=25.))
        with self.assertRaises(RuntimeError):
            paired(a,{5:True})


if __name__=='__main__':
    unittest.main()
