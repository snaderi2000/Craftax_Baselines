import unittest

import jax
import jax.numpy as jnp
import numpy as np

from experiments.branch_prediction_surprise import grid_surprise, select_surprising


class PredictionSurpriseTests(unittest.TestCase):
    def test_expected_walk_and_new_edge(self):
        # For a rightward move, the old cell one column to the right enters each
        # overlapping position. The new right edge gets an explicit predicted ID.
        before = jnp.arange(63)[None, :] % 7
        after = before.reshape(1, 7, 9)
        after = jnp.concatenate([after[:,:,1:], jnp.full((1,7,1),8)], -1).reshape(1,63)
        logits = jnp.full((1,63,18),-12.).at[:,:,8].set(0.).at[:,:,-1].set(12.)
        motion = jax.nn.one_hot(jnp.array([2]), 5)
        surprise = grid_surprise(logits,before,after,motion)
        self.assertLess(float(surprise.max()), .001)
        unexpected = after.at[0,31].set(12)
        self.assertGreater(float(grid_surprise(logits,before,unexpected,motion)[0,31]), 10.)

    def test_priority_follows_latest_prediction(self):
        n = 8
        batch = dict(root_terrain=jnp.zeros((n,4,63),int),root_mob=jnp.zeros((n,4,63),int),
                     root_player=jnp.zeros((n,4,41)),terrain=jnp.zeros((n,63),int),
                     mob=jnp.zeros((n,63),int),action=jnp.zeros(n,int),player=jnp.zeros((n,22)),
                     delta=jnp.zeros((n,2),int),done=jnp.zeros(n,bool),
                     reward=jnp.array([0.,0.,0.,0.,0.,0.,6.,5.]),row=jnp.arange(n))
        shapes = dict(terrain=(63,18),mob=(63,17),counts=(16,10),facing=(4,),motion=(5,),
                      sleep=(),done=(),reward=(),light=())
        def predict(reward, history):
            output = {k:jnp.zeros((len(history),17,*shape)) for k,shape in shapes.items()}
            output['reward'] = output['reward'].at[:,0].set(reward)
            return output
        first, stats = select_surprising(0.,predict,batch,2,2)
        np.testing.assert_array_equal(first['row'],[0,1,6,7])
        self.assertGreater(float(stats['selected_score']),float(stats['candidate_score']))
        second, _ = select_surprising(6.,predict,batch,2,2)
        self.assertTrue(set(np.asarray(second['row'])[2:]) <= {2,3,4,5})


if __name__ == '__main__':
    unittest.main()
