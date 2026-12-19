"""Reconstruct a saved spectator episode from its logged actions on CPU.

Only write observations and actions, after verifying the initial observation,
every logged reward, and every terminal flag. No policy is loaded.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=repo / "concept_mapping/runs/sru_v3_xyt_14b_world_replays_seed271126")
    parser.add_argument("--wrapper-repo", type=Path, default=repo.parent / "Craftax_Baselines-fast")
    parser.add_argument("--config", type=Path, help="Observation-wrapper configuration from the original capture")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.wrapper_repo.resolve()))
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax
    import jax.numpy as jnp
    from craftax.craftax_classic.constants import Action
    from craftax.craftax_env import make_craftax_env_from_name
    from symbolic_map_memory import with_map_memory
    from symbolic_motion_inputs import with_motion_inputs
    from wrappers import ClassicLavaPenaltyWrapper

    config_path = args.config or args.wrapper_repo / "concept_mapping/runs/sru_1024_xyt_8b_to_15b_dp4_nvlink_bf16/gru/inference_config.json"
    cfg = json.loads(config_path.read_text())
    run = json.loads((args.source / "summary.json").read_text())
    meta = next(record for record in run["episodes"] if record["episode"] == args.episode)
    if not run["independent_episode_seeds"] or run["death_penalty"] or run["diamond_reward"] != 1 or run["plant_reward"] != 1:
        raise ValueError("Replay expects independent reset seeds and the original reward configuration")
    with (args.source / f"episode_{args.episode:02d}_actions.csv").open() as f:
        rows = list(csv.DictReader(f))
    if len(rows) != meta["steps"] or any(int(row["step"]) != i for i, row in enumerate(rows)):
        raise ValueError("Log length or step indices disagree with the recorded episode")
    actions = np.array([Action[row["action"]].value for row in rows], dtype=np.int32)
    env = make_craftax_env_from_name(cfg["ENV_NAME"], auto_reset=False)
    env = with_motion_inputs(with_map_memory(ClassicLavaPenaltyWrapper(env, run["lava_penalty"]), cfg), cfg)
    key = jax.random.fold_in(jax.random.PRNGKey(run["seed"]), args.episode)
    key, reset_key, _ = jax.random.split(key, 3)
    obs, state = env.reset(reset_key, env.default_params)
    initial = np.asarray(obs)
    digest = hashlib.sha256(initial.tobytes()).hexdigest()
    if digest != meta["initial_observation_sha256"]:
        raise ValueError(f"Initial observation hash {digest} differs from {meta['initial_observation_sha256']}")
    print(f"Verified initial observation {digest}", flush=True)

    def advance(carry, action):
        state, key = carry
        key, step_key = jax.random.split(key)
        obs, state, reward, done, _ = env.step(step_key, state, action, env.default_params)
        return (state, key), (obs, reward, done)

    # Scan logged actions without a reset, including the terminal successor.
    _, (successors, rewards, dones) = jax.jit(lambda carry, acts: jax.lax.scan(advance, carry, acts))(
        (state, key), jnp.asarray(actions)
    )
    rewards, dones = np.asarray(rewards), np.asarray(dones)
    reward_diff = abs(rewards.astype(np.float64) - [float(r["reward"]) for r in rows])
    done_match = dones == [r["done"] == "True" for r in rows]
    bad = np.flatnonzero((reward_diff > 1e-5) | ~done_match)
    if len(bad):
        raise ValueError(f"Log mismatch on {len(bad)} steps, first at {bad[0]}")
    if dones[:-1].any() or bool(dones[-1]) != bool(meta["terminated"]):
        raise ValueError("Unexpected episode boundary")
    observations = np.concatenate((initial[None], np.asarray(successors)))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, obs=observations, act=actions)
    print(f"Wrote {len(actions)} verified transitions to {args.output}; maximum reward error {reward_diff.max()}", flush=True)


if __name__ == "__main__":
    main()
