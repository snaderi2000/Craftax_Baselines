import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax

from models.looped_symbolic_world import SymbolicWorld, WorldTrainState, losses, optimizer, update
from ppo_rnn_og import ActorCriticRNN


class LoopedWorldTests(unittest.TestCase):
    def test_factual_branch_matches_all_actions_and_loops_share_weights(self):
        key = jax.random.PRNGKey(3)
        obs = jax.random.normal(key,(2,1364))
        actions = jnp.broadcast_to(jnp.arange(17),(2,17))
        model = SymbolicWorld()
        params = model.init(key,obs,actions)
        self.assertEqual(set(k for k in params['params'] if 'block' in k),{'shared_block'})
        all_features = model.apply(params,obs,actions)
        selected = jnp.array([2,8])
        single = model.apply(params,obs,selected[:,None])
        np.testing.assert_allclose(all_features[jnp.arange(2),selected],single[:,0],atol=2e-5)
        three = model.apply(params,obs,selected[:,None])
        one = SymbolicWorld(loops=1).apply(params,obs,selected[:,None])
        self.assertGreater(float(jnp.max(abs(three-one))),1e-3)

    def test_terminal_reset_mask_and_policy_replay(self):
        rng = jax.random.PRNGKey(6)
        obs = jax.random.uniform(rng,(1,2,1364))
        net = ActorCriticRNN(17,dict(LAYER_SIZE=8,LOOPED_WORLD_MODEL=True,GRU_CONCAT_OBSERVATION=True))
        reset = jnp.zeros((1,2),bool)
        carry = jnp.zeros((2,8))
        params = net.init(rng,carry,(obs,reset))
        params['params']['world_readout']['kernel'] += .1
        _,pi,_,features,_ = net.apply(params,carry,(obs,reset),return_world=True)
        replay = net.apply(params,carry,(obs,reset),stored_world=features)[1]
        np.testing.assert_allclose(pi.logits,replay.logits,atol=1e-6)
        q = params['params']['symbolic_world']
        actions = jnp.array([4,1])
        end = jnp.array([True,False])
        rewards = jnp.array([-4.,1.])
        _,a = losses(q,obs[0],actions,obs[0],rewards,end)
        _,b = losses(q,obs[0],actions,obs[0].at[0].set(123.),rewards,end)
        np.testing.assert_allclose(a['training/wm_observation_loss'],b['training/wm_observation_loss'])
        state = WorldTrainState.create(apply_fn=net.apply,params=params,tx=optax.adam(.001),
                                      world_opt=optimizer.init(q))
        traj = SimpleNamespace(obs=obs, action=actions[None], reward=rewards[None], done=reset)
        updated,metrics = update(state,traj,obs[0],end,rng)
        self.assertTrue(all(np.isfinite(float(v)) for v in metrics.values()))
        self.assertFalse(np.array_equal(q['row']['kernel'],updated.params['params']['symbolic_world']['row']['kernel']))
        np.testing.assert_array_equal(params['params']['Dense_0']['kernel'],updated.params['params']['Dense_0']['kernel'])
