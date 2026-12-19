"""Multiple inference temperatures and shared evaluation GPU serialization."""
import os
import unittest
from cap_reward_shaped_runs import evaluation_jobs,try_evaluation_lock,pending_common_evaluations


class EvaluationSchedulingTests(unittest.TestCase):
    def test_parent_continuing_past_fork_does_not_supply_branch_results(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from cap_reward_shaped_runs import checkpoints,inherited_checkpoints
        with TemporaryDirectory() as root:
            parent,branch=(Path(root)/name for name in ('parent','branch'))
            for run,step in ((parent,10),(parent,20),(parent,40),(branch,30)):
                checkpoint=run/'files/policies'/str(step)
                checkpoint.mkdir(parents=True)
                (checkpoint/'_METADATA').touch()
            inherited=inherited_checkpoints([parent],parent/'files/policies/20')
            own=checkpoints([branch])
            self.assertEqual(set(inherited|own),{10,20,30})
            self.assertEqual(own[max(own)],branch/'files/policies/30')

    def test_deferred_checkpoints_are_evaluated_in_order_after_training(self):
        targets=[('10m',10,1.),('25m',25,1.),('50m',50,1.)]
        available={10:'first',25:'second',100:'final'}
        self.assertEqual(pending_common_evaluations(targets,set(),available),
                         [('10m','first',1.),('25m','second',1.)])
        self.assertEqual(pending_common_evaluations(targets,{'10m'},available),[('25m','second',1.)])

    def test_default_and_multiple_temperatures(self):
        targets,final=evaluation_jobs({'common_checkpoints':[['early',65536]]})
        self.assertEqual(targets,[('early',65536,1.)]);self.assertEqual(final,[('wallclock',1.)])
        targets,final=evaluation_jobs({'common_checkpoints':[['early',65536]],'temperatures':[1.,.25]})
        self.assertEqual(targets,[('early',65536,1.),('early_t0p25',65536,.25)])
        self.assertEqual(final,[('wallclock',1.),('wallclock_t0p25',.25)])

    def test_gpu_lock_is_exclusive_until_released(self):
        # A dedicated synthetic ID tests the lock protocol without touching GPUs.
        test_gpu = -os.getpid()
        first=try_evaluation_lock(test_gpu)
        try:
            self.assertIsNotNone(first)
            second=try_evaluation_lock(test_gpu)
            self.assertIsNone(second)
        finally:first.close()
        third=try_evaluation_lock(test_gpu)
        self.assertIsNotNone(third);third.close()


if __name__=='__main__':unittest.main()
