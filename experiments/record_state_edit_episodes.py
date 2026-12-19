"""Replay recorded actions through a black-box environment; export full pre/post states."""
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

RUNS = ROOT / "concept_mapping/runs"
OUT = RUNS / "induced_state_edits_v1"


def flatten(state):
    return {"/".join(entry.name for entry in path):np.asarray(value)
            for path,value in jax.tree_util.tree_flatten_with_path(state)[0]}


def main():
    out=OUT/"episodes"
    out.mkdir(parents=True,exist_ok=True)
    env=make_craftax_env_from_name("Craftax-Classic-Symbolic-v1",False)
    reset=jax.jit(lambda k:env.reset(k,env.default_params))
    def advance(carry,action):
        state,key=carry
        stream,_,env_key=jax.random.split(key,3)
        obs,next_state,_,done,_=env.step(env_key,state,action,env.default_params)
        return (next_state,stream),(next_state,obs,done)
    chunk=64
    run=jax.jit(lambda carry,actions:jax.lax.scan(advance,carry,actions))
    manifest={}
    for group,source in (("train","blind_replays"),("test","confirmation_replays")):
        folder=RUNS/"observable_world_model_v2"/source
        dest=out/group
        dest.mkdir(exist_ok=True)
        manifest[group]=[]
        inputs=json.loads((folder/"manifest.json").read_text())["games"]
        for record in inputs:
            seed=record["seed"]
            path=folder/record["path"]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==record["sha256"]
            with np.load(path) as f:
                actions,observations,ends=f["act"],f["obs"][:,:1345],f["done"]
            key=jax.random.PRNGKey(seed)
            obs,state=reset(key)
            np.testing.assert_array_equal(obs,observations[0])
            values={name:[array[None]] for name,array in flatten(state).items()}
            carry=(state,jax.random.fold_in(key,1))
            for start in range(0,len(actions),chunk):
                a=actions[start:start+chunk]
                carry,(states,pred,done)=run(carry,np.pad(a,(0,chunk-len(a))))
                np.testing.assert_array_equal(np.asarray(pred)[:len(a)],observations[start+1:start+len(a)+1])
                np.testing.assert_array_equal(np.asarray(done)[:len(a)],ends[start:start+len(a)])
                for name,series in flatten(states).items():
                    values[name].append(series[:len(a)])
            dest_path=dest/f"{seed}.npz"
            np.savez_compressed(dest_path,actions=actions,**{k:np.concatenate(v) for k,v in values.items()})
            manifest[group].append(dict(seed=seed,steps=len(actions),file=dest_path.name,source_sha256=record["sha256"]))
        print(group,sum(r['steps'] for r in manifest[group]),'transitions verified',flush=True)
    (OUT/"episodes.json").write_text(json.dumps(manifest,indent=2)+"\n")

if __name__=="__main__":
    main()
