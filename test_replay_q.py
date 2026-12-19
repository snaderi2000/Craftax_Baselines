import unittest

import jax
import jax.numpy as jnp
import numpy as np

from models.replay_q import targets
from ppo_rnn_og import ActorCriticRNN


class ReplayQTest(unittest.TestCase):
    def test_double_q_and_terminal(self):
        online = jnp.array([[2., 3.], [4., 1.]])
        target = jnp.array([[10., 4.], [9., 0.]])
        y = targets(online,target,jnp.array([1.,-4.]),jnp.array([False,True]),.5)
        np.testing.assert_array_equal(y,[3.,-4.])

    def test_replayed_bias_matches_collection_and_gradient_paths(self):
        cfg = dict(LAYER_SIZE=8, GRU_CONCAT_OBSERVATION=True,Q_REPLAY_MODE='guided')
        net = ActorCriticRNN(17,cfg)
        carry = jnp.zeros((2,8))
        inputs = (jax.random.normal(jax.random.PRNGKey(31),(4,2,12)),jnp.zeros((4,2),bool))
        variables = net.init(jax.random.PRNGKey(32),carry,inputs)
        variables['params']['q_beta'] = jnp.array(.4)
        _, policy, _, q, logits = net.apply(variables,carry,inputs,return_q=True)
        actions = jnp.argmax(q,-1)
        def logp(params):
            replayed = net.apply(params,carry,inputs,stored_q=q)[1]
            return replayed.log_prob(actions).mean()
        np.testing.assert_allclose(logp(variables),policy.log_prob(actions).mean(),rtol=1e-6)
        grad = jax.grad(logp)(variables)['params']
        self.assertGreater(float(grad['q_beta']),0.)
        self.assertTrue(all(np.count_nonzero(x)==0 for x in jax.tree.leaves(grad['action_values'])))
        control = ActorCriticRNN(17,dict(cfg,Q_REPLAY_MODE='control'))
        control_policy = control.apply(variables,carry,inputs)[1]
        np.testing.assert_allclose(control_policy.probs,jax.nn.softmax(logits,-1),atol=1e-6)

    def test_raw_q_is_independent_of_memory_motion_and_ppo_encoder(self):
        from models.replay_q import ActionValues
        cfg = dict(LAYER_SIZE=8, GRU_CONCAT_OBSERVATION=True, Q_REPLAY_MODE='guided',
                   Q_REPLAY_INPUT='raw')
        net = ActorCriticRNN(17,cfg)
        key = jax.random.PRNGKey(153)
        obs = jax.random.normal(key,(1,2,1364))
        reset = jnp.zeros((1,2),bool)
        carry = jnp.zeros((2,8))
        params = net.init(key,carry,(obs,reset))
        q_params = params['params']['action_values']
        expected = ActionValues(17).apply({'params':q_params},obs[..., :1345])
        self.assertCountEqual([layer['kernel'].shape for layer in q_params.values()],[(1345,128),(128,17)])
        params['params']['Dense_0']['kernel'] *= 0
        changed = obs.at[...,1345:].set(42)
        actual = net.apply(params,carry+1,(changed,reset),return_q=True)[3]
        np.testing.assert_array_equal(expected,actual)

    def test_c51_projection_conserves_mass_and_handles_terminals(self):
        from models.replay_q import project_returns, support
        probs = jax.nn.softmax(jax.random.normal(jax.random.PRNGKey(8),(5,51)),axis=-1)
        projected = project_returns(probs,jnp.array([0.,-5.7,27.,-9.,0.]),
                                    jnp.array([False,True,True,True,True]),1.)
        self.assertTrue(np.all(projected>=0))
        np.testing.assert_allclose(projected.sum(-1),1.,atol=2e-6)
        np.testing.assert_allclose(projected[0],probs[0],atol=2e-6)
        np.testing.assert_allclose(projected[1,:2],[.5,.5],atol=2e-6)
        np.testing.assert_allclose(projected[2,-1],1.,atol=2e-6)
        np.testing.assert_allclose(projected[3,0],1.,atol=2e-6)
        np.testing.assert_allclose(projected[4]@support(),0.,atol=2e-6)

    def test_c51_double_action_selection_and_bounded_inference(self):
        from models.replay_q import ActionValues, action_logits, support
        head = ActionValues(17,categorical=True)
        obs = jax.random.normal(jax.random.PRNGKey(90),(4,2,1345))
        params = head.init(jax.random.PRNGKey(91),obs)
        logits = head.apply(params,obs,return_logits=True)
        values = head.apply(params,obs)
        self.assertEqual(logits.shape,(4,2,17,51))
        self.assertTrue(np.all((values>=-6)&(values<=24)))
        # Make target-head and online-head rankings disagree.
        best = jnp.argmax(values,axis=-1)
        target_logits = jnp.roll(logits,1,axis=-2)
        selected = action_logits(target_logits,best)
        target_values = (jax.nn.softmax(target_logits,axis=-1)*support()).sum(-1)
        np.testing.assert_allclose((jax.nn.softmax(selected,axis=-1)*support()).sum(-1),
                                   jnp.take_along_axis(target_values,best[...,None],axis=-1)[...,0],rtol=1e-6)
