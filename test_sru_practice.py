"""Check recurrent state restoration and behavior-policy/PPO replay consistency."""
import unittest
import jax
import jax.numpy as jnp
import numpy as np
from ppo_rnn_og import ActorCriticRNN


class PracticeCarryTest(unittest.TestCase):
    @jax.default_matmul_precision('highest')
    def test_restore_is_identical_online_and_during_replay(self):
        cfg=dict(LAYER_SIZE=16, MOTION_INPUTS=True,SRU_GRU=True,GRU_CONCAT_OBSERVATION=True)
        bare=ActorCriticRNN(17,cfg)
        model=ActorCriticRNN(17,dict(cfg,SRU_PRACTICE_BANK='enabled'))
        obs=jax.random.normal(jax.random.PRNGKey(1),(5,2,1364))
        incoming=jax.random.normal(jax.random.PRNGKey(2),(5,2,16))
        flags=jnp.array([[True,False],[False,False],[False,False],[False,True],[False,False]])
        dones=jnp.array([[False,False],[False,False],[False,False],[True,True],[False,False]])
        init=jnp.zeros((2,16))
        params=bare.init(jax.random.PRNGKey(3),init,(obs,dones))
        augmented=jnp.concatenate((obs,incoming,flags[...,None]),axis=-1)
        full,dist,values=model.apply(params,init,(augmented,dones))
        h=init
        for t in range(5):
            h=jnp.where(flags[t,:,None],incoming[t],h)
            h,pi,v=bare.apply(params,h,(obs[t:t+1],(dones[t]&~flags[t])[None]))
            np.testing.assert_allclose(pi.logits[0],dist.logits[t],atol=1e-6)
            np.testing.assert_allclose(v[0],values[t],atol=1e-6)
        np.testing.assert_allclose(h,full,atol=1e-6)
