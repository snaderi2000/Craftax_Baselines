import unittest

from ppo_rnn_og import jax  # Use the same JAX compatibility layer as the trainer.
import distrax
import jax.numpy as jnp
import numpy as np

from network_idbd import curvature_probe, network_idbd


class LinearPolicy:
    def apply(self, weights, hidden, inputs):
        obs, _ = inputs
        prediction = obs * weights
        return hidden, distrax.Categorical(logits=jnp.stack([prediction, -prediction], -1)), prediction


class NetworkIDBDTest(unittest.TestCase):
    def test_meta_direction_trace_and_quiescent_weights(self):
        weights = jnp.array([0., 0., 0.])
        optimizer = network_idbd(.01, .001, 1.)
        state = optimizer.init(weights)
        grad = jnp.array([.2, .2, 0.])
        curvature = jnp.array([.3, .3, .3])
        step, state = optimizer.update(grad, state, weights, curvature=curvature)
        np.testing.assert_allclose(state.trace, step)
        previous = state.trace
        grad = jnp.array([.2, -.2, 0.])
        step, state = optimizer.update(grad, state, weights, curvature=curvature)
        self.assertGreater(float(state.log_gain[0]), 0)
        self.assertLess(float(state.log_gain[1]), 0)
        self.assertEqual(float(state.log_gain[2]), 0)
        np.testing.assert_allclose(state.trace[:2], (1+step[:2]/grad[:2]*curvature[:2])*previous[:2]+step[:2], atol=1e-7)

    def test_fisher_and_value_diagonal(self):
        x = jnp.array([1., 2.])
        model = LinearPolicy()
        keys = jax.random.split(jax.random.PRNGKey(1), 8192)
        def estimate(key):
            return curvature_probe(model, 0., None, x, None, key, .5)
        # At zero logits, the score is equiprobably +x or -x. Value Jacobian is x.
        self.assertAlmostEqual(float(jax.vmap(estimate)(keys).mean()), 1.5*float((x*x).mean()), delta=.12)

    def test_sutton_1992_matches_independent_scalar_reference(self):
        from network_idbd import sutton_idbd
        import math
        alpha0, theta = .05, .01
        xs = [[1.,2.,0.],[-.5,1.,0.],[8.,0.,0.],[0.,-1.,0.]] * 8
        ys = [.8,-.2,1.1,-.3] * 8
        w = [0.]*3
        h = [0.]*3
        beta = [math.log(alpha0)]*3
        actual = jnp.zeros(3)
        tx = sutton_idbd(alpha0,theta,float('inf'))
        state = tx.init(actual)
        for x,y in zip(xs,ys):
            delta = y-sum(v*z for v,z in zip(w,x))
            for i in range(3):
                beta[i] += theta * delta*x[i]*h[i]
                alpha = math.exp(beta[i])
                dw = alpha*delta*x[i]
                w[i] += dw
                h[i] = h[i]*max(0.,1.-alpha*x[i]**2)+dw
            features = jnp.array(x)
            grad = (actual @ features-y)*features
            dw, state = tx.update(grad,state,curvature=features**2)
            actual = actual + dw
            for a,b in [(actual,w),(state.beta,beta),(state.trace,h)]:
                np.testing.assert_allclose(a,b,rtol=1e-5,atol=3e-6)
