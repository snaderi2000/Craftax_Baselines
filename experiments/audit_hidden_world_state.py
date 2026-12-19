"""Exhibit two Classic states with equal public inputs and distinct visible successors."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Action
from craftax.craftax_env import make_craftax_env_from_name


OUTPUT = (Path(__file__).resolve().parents[1] / "concept_mapping/runs"
          / "full_world_transition_program_v1/hidden_state_witness.json")


def witness():
    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
    params = env.default_params
    reset_seed, step_seed = 205028, 427
    _, base = env.reset(jax.random.PRNGKey(reset_seed), params)
    # Both timer values are in the live counter's ordinary range. Keep every
    # other field from the same world so the counter is the only intervention.
    states = [base.replace(player_thirst=jnp.float32(value)) for value in (19, 20)]
    leaves = [dict((jax.tree_util.keystr(path), value) for path, value in
                   jax.tree_util.tree_flatten_with_path(state)[0]) for state in states]
    field_differences = [name for name in leaves[0]
                         if not np.array_equal(leaves[0][name], leaves[1][name])]
    assert field_differences == [".player_thirst"], field_differences
    before = [np.asarray(env.get_obs(state)) for state in states]
    assert before[0].shape == before[1].shape == (1345,)
    assert before[0].tobytes() == before[1].tobytes()
    action = jnp.int32(Action.NOOP.value)
    step_key = jax.random.PRNGKey(step_seed)
    outcomes = [env.step(step_key, state, action, params) for state in states]
    after = [np.asarray(out[0]) for out in outcomes]
    changed_indices = np.flatnonzero(after[0] != after[1]).tolist()
    drink_before = [int(state.player_drink) for state in states]
    drink_after = [int(out[1].player_drink) for out in outcomes]
    assert drink_before == [9, 9] and drink_after == [9, 8]
    assert changed_indices == [1337] and all(not bool(out[3]) for out in outcomes)
    return {
        "environment": env.name, "auto_reset": False, "reset_seed": reset_seed,
        "step_key": np.asarray(step_key).tolist(), "action": int(action),
        "action_name": Action.NOOP.name, "platform": jax.default_backend(),
        "construction": "Two staged simulator states on one reset map; only the "
                        "hidden pre-action thirst timer differs.",
        "input_full_state_fields_differing": field_differences,
        "input_public_observation_width": int(before[0].size),
        "input_public_observation_dtype": str(before[0].dtype),
        "input_public_observations_byte_equal": True,
        "input_public_observation_sha256": hashlib.sha256(before[0].tobytes()).hexdigest(),
        "pre_thirst_timer": [float(state.player_thirst) for state in states],
        "post_thirst_timer": [float(out[1].player_thirst) for out in outcomes],
        "pre_drink": drink_before, "post_drink": drink_after,
        "output_public_observation_indices_differing": changed_indices,
        "output_encoded_drink": [float(obs[1337]) for obs in after],
        "done": [bool(out[3]) for out in outcomes],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = witness()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"Identical observation, action and key; next drink {result['post_drink']}")
