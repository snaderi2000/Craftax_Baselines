"""Check seeded lane equivalence and actual reset work under JIT and scan."""
from collections import Counter
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from on_demand_resets import OnDemandResetBatch
from wrappers import AutoResetEnvWrapper, BatchEnvWrapper


class TinyWorld:
    """Expose both PRNG streams and terminal data, independent of hidden lane IDs."""

    def __init__(self, record_reset=None):
        self.record_reset = record_reset

    def reset(self, key, params):
        if self.record_reset is not None:
            # The key is a mapped input. A constant callback argument could
            # accidentally count a batched world generator just once.
            jax.debug.callback(self.record_reset, key)
        obs = jnp.stack((key, key ^ jnp.uint32(params)))
        state = dict(world=key, age=jnp.int32(0), memory=(obs, jnp.bool_(False)))
        return obs, state

    def step(self, key, state, action, params):
        done = (action & 1) != 0
        age = state["age"] + 1
        obs = jnp.stack((key, state["memory"][0][1] ^ key ^ action.astype(jnp.uint32)))
        nxt = dict(world=state["world"], age=age, memory=(obs, done))
        reward = (age + action + params).astype(jnp.float32) / 8
        info = dict(step_key=key, prior_world=state["world"], terminal_obs=obs,
                    ended=done, prior_age=state["age"])
        return obs, nxt, reward, done, info


class OnDemandTest(unittest.TestCase):
    def assert_equal_tree(self, expected, actual):
        leaves, structure = jax.tree_util.tree_flatten(expected)
        other, other_structure = jax.tree_util.tree_flatten(actual)
        self.assertEqual(structure, other_structure)
        for i, (a, b) in enumerate(zip(leaves, other)):
            self.assertEqual(a.dtype, b.dtype)
            np.testing.assert_array_equal(a, b, err_msg=f"pytree leaf {i}")

    def check_rollout(self, n, terminations):
        calls = []

        def record(keys):
            calls.extend(tuple(row) for row in np.asarray(keys).reshape(-1, 2).tolist())

        ref = BatchEnvWrapper(AutoResetEnvWrapper(TinyWorld()), n)
        test = OnDemandResetBatch(TinyWorld(record), n)
        mask = np.zeros((len(terminations), n), dtype=bool)
        for i, lanes in enumerate(terminations):
            mask[i, list(lanes)] = True
        actions = 2 * np.arange(mask.size, dtype=np.int32).reshape(mask.shape) + mask
        keys = jax.random.split(jax.random.PRNGKey(1234), len(mask) + 1)
        params = 37

        def rollout(env):
            @jax.jit
            def run(keys, actions):
                initial = env.reset(keys[0], params)

                def tick(state, inputs):
                    key, action = inputs
                    result = env.step(key, state, action, params)
                    return result[1], result

                _, outputs = jax.lax.scan(tick, initial[1], (keys[1:], actions))
                return initial, outputs

            return jax.device_get(run(keys, jnp.asarray(actions)))

        expected = rollout(ref)
        actual = rollout(test)
        jax.effects_barrier()
        self.assert_equal_tree(expected, actual)
        initial, (_, states, _, done, info) = actual
        np.testing.assert_array_equal(done, mask)
        np.testing.assert_array_equal(info["ended"], mask)
        np.testing.assert_array_equal(states["age"], np.where(mask, 0, info["prior_age"] + 1))

        # Count executed resets, including the initial batch. Callback order
        # need not match lane order. Output order is checked above, bit for bit.
        initial_keys = initial[1]["world"]
        reset_keys = states["world"][mask]
        required = np.concatenate((initial_keys, reset_keys))
        self.assertEqual(len(calls), n + int(mask.sum()))
        self.assertEqual(Counter(calls), Counter(map(tuple, required.tolist())))

    def test_no_completions(self):
        self.check_rollout(7, [(), (), ()])

    def test_sparse_dense_overflow_and_consecutive(self):
        # More than 16 simultaneous completions, including the final index,
        # and a non-power-of-two batch expose padded lanes and dropped tails.
        self.check_rollout(19, [
            (), (18,), (0, 3, 9, 18), range(1, 19), range(19),
            range(19), (1, 2, 8, 11, 15, 16, 17), (), (0,),
        ])

    def test_one_lane(self):
        self.check_rollout(1, [(), (0,), (0,), (), (0,)])



class TransformationTest(unittest.TestCase):
    def test_no_double_autoreset(self):
        with self.assertRaises(ValueError):
            OnDemandResetBatch(AutoResetEnvWrapper(TinyWorld()), 4)

    def test_outer_vmap_is_rejected(self):
        env=OnDemandResetBatch(TinyWorld(),4)
        k=jax.random.PRNGKey(42)
        actions=jnp.arange(4)
        state=env.reset(k,17)[1]
        with self.assertRaisesRegex(ValueError,'unbatched trainer'):
            jax.vmap(lambda x:env.step(x,state,actions,17))(jax.random.split(k,2))

if __name__ == "__main__":
    unittest.main()
