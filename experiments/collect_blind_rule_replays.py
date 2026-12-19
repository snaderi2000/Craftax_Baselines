"""Collect complete held-out games from a frozen plain 100M PPO checkpoint on CPU."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from craftax.craftax_env import make_craftax_env_from_name
from evaluate_reward_shaped_ppo import select_policy_actions
from experiments.audit_early_action_effects import load_arm
from experiments.offline_transition_data import load_transitions
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from symbolic_motion_inputs import with_motion_inputs

RUNS = ROOT / "concept_mapping/runs"
ARM = RUNS / "early_action_effects_100m/seed50/control/gru"
OUTPUT = RUNS / "observable_world_model_v2/blind_replays"
CHUNK = 128


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-seed", type=int, default=525810)
    parser.add_argument("--games", type=int, default=12)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.games < 1 or not 0 <= args.first_seed <= 2**32-args.games:
        parser.error("Expected a nonempty range of distinct PRNGKey seeds.")
    args.output.mkdir(parents=True, exist_ok=True)

    cfg, params, summary = load_arm(ARM, "control")
    env = with_motion_inputs(make_craftax_env_from_name(cfg["ENV_NAME"], False), cfg)
    reset = jax.jit(jax.vmap(lambda k: env.reset(k, env.default_params)))
    step = jax.vmap(lambda k, s, a: env.step(k, s, a, env.default_params))
    policy = ActorCriticRNN(17, cfg)
    seeds = np.arange(args.first_seed, args.first_seed+args.games, dtype=np.uint32)
    keys = jax.vmap(jax.random.PRNGKey)(seeds)
    obs, states = reset(keys)
    streams = jax.vmap(lambda k: jax.random.fold_in(k, 1))(keys)
    carry = (obs, states, streams, initialize_recurrent_carry(args.games, cfg))

    @jax.jit
    def simulate(carry, parameters):
        def advance(c, _):
            obs, states, keys, hidden = c
            keys = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            hidden, pi, _ = policy.apply(parameters, hidden, (obs[None], jnp.zeros((1, args.games), bool)))
            act = select_policy_actions(pi.logits[0], keys[:, 1], temperature=1.0)
            obs, states, reward, done, _ = step(keys[:, 2], states, act)
            return (obs, states, keys[:, 0], hidden), (obs, act, reward, done)
        return jax.lax.scan(advance, carry, None, length=CHUNK)

    initial = np.asarray(obs)
    archives = [dict(obs=[row[None]], act=[], reward=[], done=[]) for row in initial]
    finished = np.zeros(args.games, dtype=bool)
    games = []
    for start in range(0, int(env.default_params.max_timesteps), CHUNK):
        carry, outputs = simulate(carry, params)
        observations, actions, rewards, dones = map(np.asarray, outputs)
        for i in np.flatnonzero(~finished):
            ends = np.flatnonzero(dones[:, i])
            n = int(ends[0])+1 if len(ends) else CHUNK
            records = archives[i]
            for field, batch in zip(("obs", "act", "reward", "done"),
                                    (observations, actions, rewards, dones)):
                records[field].append(batch[:n, i].copy())
            if len(ends):
                complete = {field: np.concatenate(parts) for field, parts in records.items()}
                if complete["done"].sum() != 1 or not complete["done"][-1]:
                    raise ValueError("A stored game must end exactly at its first terminal flag.")
                path = args.output / f"seed_{seeds[i]}.npz"
                np.savez_compressed(path, **complete)
                data = load_transitions(path)
                if len(data.steps) != len(complete["act"]) or len(data.steps) > env.default_params.max_timesteps:
                    raise ValueError("Stored game did not pass transition alignment or horizon checks.")
                games.append(dict(seed=int(seeds[i]), path=path.name, steps=len(data.steps),
                                  initial_observation_sha256=hashlib.sha256(initial[i].tobytes()).hexdigest(),
                                  sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                finished[i] = True
                records.clear()
        if finished.all():
            break
        if start % 1024 == 0:
            print(f"Reached time {start + CHUNK}, {finished.sum()} of {args.games} games complete", flush=True)
    if not finished.all():
        raise RuntimeError("A held-out game exceeded the natural episode horizon.")
    manifest = dict(
        policy="plain GRU-512 PPO, frozen seed-50 control", training_steps=summary["training_steps"],
        checkpoint=summary["checkpoint"], config=str((ARM / "inference_config.json").relative_to(ROOT)),
        config_sha256=hashlib.sha256((ARM / "inference_config.json").read_bytes()).hexdigest(),
        sampling_temperature=1.0, environment=cfg["ENV_NAME"], platform=jax.default_backend(),
        horizon=int(env.default_params.max_timesteps), reset_keys="PRNGKey(seed)",
        sampling_stream="fold_in(reset_key, 1), then split(stream, 3) each step into next, policy, environment",
        auto_reset=False, games=sorted(games,key=lambda x:x["seed"]))
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Wrote {len(games)} independent games to {args.output}.", flush=True)


if __name__ == "__main__":
    main()
