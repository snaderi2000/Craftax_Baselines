"""The public clip and worker interfaces must agree inside and outside JIT."""
import os
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import unittest
import jax
import jax.numpy as jnp
import numpy as np

from experiments import trajectory_concepts_offline as tc


class TrajectoryConceptTests(unittest.TestCase):
    def test_retrospective_labels_use_action_order_and_exclude_appended_inputs(self):
        rng = np.random.default_rng(8)
        obs = np.broadcast_to(rng.random((2, 1, tc.OBS), dtype=np.float32), (2, 21, tc.OBS)).copy()
        acts = np.tile(np.arange(4).repeat(5), (2, 1))
        acts[1] = acts[1, ::-1]
        desc, _ = tc._phase_descriptors(np, obs[:, ::5], acts)
        encoder = {"mean": np.zeros(desc.shape[1], np.float32), "scale": np.ones(desc.shape[1], np.float32),
                   "centers": np.vstack([desc, np.full((14, desc.shape[1]), 10, np.float32)])}
        augmented = np.pad(obs, ((0,0), (0,0), (0,82)), constant_values=1000)
        np.testing.assert_array_equal(tc.encode_trajectory(encoder, augmented, acts), [0, 1])
        np.testing.assert_array_equal(jax.jit(tc.encode_trajectory_jax)(encoder, augmented, acts), [0, 1])

    def test_null_and_centered_commands_preserve_parent_component(self):
        rng = np.random.default_rng(3)
        params = tc._init_worker(5)
        params["action_w"] += rng.normal(0, 0.1, params["action_w"].shape).astype(np.float32)
        obs = rng.random(tc.OBS, dtype=np.float32)
        codes = jnp.arange(tc.N_CODES)
        f = jax.jit(tc.worker_residual)
        residual = np.asarray(f(params, obs, codes))
        self.assertGreater(float(residual.std()), 0.001)
        np.testing.assert_allclose(residual.mean(0), 0, atol=1e-6)
        np.testing.assert_array_equal(f(params, obs, -1), np.zeros(tc.N_ACTIONS))
        np.testing.assert_array_equal(f(params, np.pad(obs, (0, 100)), codes), residual)


if __name__ == "__main__":
    unittest.main()
