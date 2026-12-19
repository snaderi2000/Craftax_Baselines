"""Query all actions at recorded states. The rule learner only receives public arrays."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from craftax.craftax_env import make_craftax_env_from_name
from symbolic_motion_inputs import with_motion_inputs

RUNS = ROOT / "concept_mapping/runs"
OUT = RUNS / "induced_inventory_program_v1"


def collect(source, destination):
    files = sorted(source.glob("seed_*.npz"))
    manifest = json.loads((source / "manifest.json").read_text())
    records = {row["seed"]: row for row in manifest["games"]}
    seeds = [int(path.stem.split("_")[-1]) for path in files]
    assert len(seeds) == 12 and set(seeds) == set(records)
    traces, actions = [], []
    for seed, path in zip(seeds, files):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == records[seed]["sha256"]
        with np.load(path) as data:
            traces.append(data["obs"])
            actions.append(data["act"])
    lengths = np.array([len(a) for a in actions])
    action_table = np.stack([np.pad(a, (0, max(lengths)-len(a))) for a in actions], axis=1)
    env = with_motion_inputs(make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", False), {"MOTION_INPUTS":True})
    world_keys = jax.vmap(jax.random.PRNGKey)(jnp.array(seeds, jnp.uint32))
    obs, states = jax.jit(jax.vmap(lambda k: env.reset(k, env.default_params)))(world_keys)
    np.testing.assert_array_equal(obs, np.stack([t[0] for t in traces]))
    streams = jax.vmap(lambda k: jax.random.fold_in(k,1))(world_keys)
    def branch(state, key, action):
        def step(a):
            o, s, _, _, _ = env.step(key,state,a,env.default_params)
            return o, s
        outcomes, next_states = jax.vmap(step)(jnp.arange(17, dtype=jnp.int32))
        return (jax.tree_util.tree_map(lambda x:x[action], next_states),
                outcomes[action], jnp.rint(10*outcomes[:,1323:1335]).astype(jnp.int16))
    def advance(carry, acts):
        state, keys = carry
        keys = jax.vmap(lambda k: jax.random.split(k,3))(keys)
        state, actual_obs, inventories = jax.vmap(branch)(state, keys[:,2], acts)
        return (state, keys[:,0]), (actual_obs, inventories)
    chunk = 32
    run = jax.jit(lambda c, a: jax.lax.scan(advance,c,a))
    carry = states, streams
    targets = []
    for start in range(0,len(action_table),chunk):
        part=action_table[start:start+chunk]
        carry, (actual, inventories) = run(carry,np.pad(part,((0,chunk-len(part)),(0,0))))
        actual=np.asarray(actual)
        for i,n in enumerate(lengths):
            valid=min(n-start,len(part))
            if valid>0:
                np.testing.assert_array_equal(actual[:valid,i],traces[i][start+1:start+1+valid])
        targets.append(np.asarray(inventories)[:len(part)])
    stacked=np.concatenate(targets)
    np.savez_compressed(destination, observations=np.concatenate([t[:-1,:1345] for t in traces]),
        actions=np.concatenate(actions), next_inventory=np.concatenate([stacked[:n,i] for i,n in enumerate(lengths)]),
        seeds=np.repeat(seeds,lengths))
    print(destination, int(sum(lengths)), "factual successors exactly matched", flush=True)

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    for split,folder in (("train","blind_replays"),("test","confirmation_replays")):
        collect(RUNS/"observable_world_model_v2"/folder,args.out/(split+".npz"))
