"""Record raw transitions from the frozen behavior policy for the scale experiment."""
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.collect_blind_rule_replays import ARM, ActorCriticRNN, initialize_recurrent_carry, load_arm
from experiments.collect_blind_rule_replays import make_craftax_env_from_name, select_policy_actions, with_motion_inputs
from experiments.record_state_edit_episodes import flatten
from experiments.fit_state_edit_program import OUT as ORIGINAL

OUT = ORIGINAL.parent / "induced_joint_state_edits_100k"
BATCH, CHUNK, CAP = 32, 32, 768


def main():
    cfg, params, source = load_arm(ARM, "control")
    env = with_motion_inputs(make_craftax_env_from_name(cfg["ENV_NAME"], False), cfg)
    policy = ActorCriticRNN(17, cfg)
    reset = jax.jit(jax.vmap(lambda k: env.reset(k, env.default_params)))
    step = jax.vmap(lambda k, s, a: env.step(k, s, a, env.default_params))

    @jax.jit
    def simulate(carry, params):
        def advance(carry, _):
            obs, state, keys, hidden = carry
            keys = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            hidden, pi, _ = policy.apply(params, hidden, (obs[None], jnp.zeros((1, BATCH), bool)))
            act = select_policy_actions(pi.logits[0], keys[:, 1], temperature=1.0)
            obs, state, _, done, _ = step(keys[:, 2], state, act)
            return (obs, state, keys[:, 0], hidden), (state.env_state, act, done)
        return jax.lax.scan(advance, carry, None, length=CHUNK)

    old_count = sum(r["steps"] for r in json.loads((ORIGINAL / "episodes.json").read_text())["train"])
    manifest = dict(checkpoint=source["checkpoint"], original_count=old_count, episode_cap=CAP)
    for split, first, target in [("fresh", 528000, 1), ("train", 527000, 100000-old_count)]:
        folder = OUT / split
        folder.mkdir(parents=True, exist_ok=True)
        records, total = [], 0
        while total < target:
            seeds = list(range(first+len(records), first+len(records)+BATCH))
            paths = [folder / f"{s}.npz" for s in seeds]
            if not all(p.exists() for p in paths):
                keys = jax.vmap(jax.random.PRNGKey)(np.array(seeds, np.uint32))
                obs, state = reset(keys)
                carry = (obs, state, jax.vmap(lambda k: jax.random.fold_in(k, 1))(keys),
                         initialize_recurrent_carry(BATCH, cfg))
                initial = flatten(state.env_state)
                buffers = [{k:[v[i:i+1]] for k,v in initial.items()} for i in range(BATCH)]
                actions = [[] for _ in seeds]
                alive = np.ones(BATCH, bool)
                for _ in range(0, CAP, CHUNK):
                    carry, (states, act, done) = simulate(carry, params)
                    raw, act, done = flatten(states), np.asarray(act), np.asarray(done)
                    for i in np.flatnonzero(alive):
                        ends = np.flatnonzero(done[:,i])
                        n = int(ends[0])+1 if len(ends) else CHUNK
                        actions[i].append(act[:n,i].copy())
                        for k in raw:
                            buffers[i][k].append(raw[k][:n,i].copy())
                        if len(ends):
                            alive[i] = False
                    if not alive.any():
                        break
                for i, path in enumerate(paths):
                    temp = path.with_suffix(".tmp.npz")
                    np.savez(temp, actions=np.concatenate(actions[i]),
                             **{k:np.concatenate(v) for k,v in buffers[i].items()})
                    temp.replace(path)
            for seed, path in zip(seeds, paths):
                with np.load(path) as data:
                    length = len(data["actions"])
                records.append(dict(seed=seed, steps=length))
                total += length
            print(split, "worlds", len(records), "transitions", total, flush=True)
        manifest[split] = records
        (OUT / "collection.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    main()
