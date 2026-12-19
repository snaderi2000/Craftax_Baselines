"""Test all actions at randomly chosen fresh states using a common environment draw."""
import json
from pathlib import Path
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from craftax.craftax_env import make_craftax_env_from_name
from experiments.scale_joint_state_edits import ORIGINAL, OUT, equal, read
from models.joint_state_edits import JointStateEditProgram


def main():
    files = sorted((OUT/"fresh").glob("*.npz"))
    assert len(files) == 32
    rng = np.random.default_rng(527999)
    parts = []
    for path in files:
        state, actions, _ = read([path])
        rows = np.sort(rng.choice(len(actions),16,replace=False))
        parts.append({k:v[rows] for k,v in state.items()})
    initial = {k:np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n, width = len(initial["timestep"]), 17
    actions = np.tile(np.arange(width, dtype=np.int32),n)
    old = {k:np.repeat(v,width,axis=0) for k,v in initial.items()}
    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1",False)
    _, schema = jax.eval_shape(lambda k:env.reset(k,env.default_params),jax.random.PRNGKey(0))
    fields,tree = jax.tree_util.tree_flatten_with_path(schema)
    names = ["/".join(seg.name for seg in path) for path,_ in fields]
    step = jax.jit(jax.vmap(lambda k,s,a:env.step(k,s,a,env.default_params)[1]))
    keys = np.repeat(np.asarray(jax.random.split(jax.random.PRNGKey(527998),n)),width,axis=0)
    out = {k:[] for k in old}
    for i in range(0,len(actions),128):
        s = slice(i,i+128)
        new = step(keys[s],tree.unflatten([old[k][s] for k in names]),actions[s])
        for k,v in zip(names,jax.tree_util.tree_leaves(new)):
            out[k].append(np.asarray(v))
    truth = {k:np.concatenate(v) for k,v in out.items()}
    def gains(s):
        return (s["achievements"] & ~old["achievements"]).sum(axis=1).reshape(n,width)
    actual = gains(truth)
    eligible = actual.max(axis=1)>actual.min(axis=1)
    record = dict(states=n, branches=len(actions), states_with_different_achievement_gains=int(eligible.sum()))
    for size in (5711,25000,100000):
        path = OUT/f"program_{size}.json" if size!=5711 else ORIGINAL.parent/"induced_joint_state_edits_v1/program.json"
        model = JointStateEditProgram(json.loads(path.read_text()))
        pred = model.predict_batch(old,actions)
        predicted = gains(pred)
        best = predicted == predicted.max(axis=1, keepdims=True)
        optimal = actual == actual.max(axis=1, keepdims=True)
        exact = equal(pred,truth,["map","achievements",*[k for k in old if k.startswith("inventory/")]])
        correct = ((best & optimal).sum(axis=1)/best.sum(axis=1))[eligible]
        record[str(size)] = dict(
            exact_joint_mechanics=int(exact.sum()), gain_calls=int((predicted>0).sum()),
            true_gain_branches=int((actual>0).sum()), true_positive_gain_calls=int(((predicted>0)&(actual>0)).sum()),
            expected_best_action_rate=float(correct.mean()),
            uniform_best_action_rate=float(optimal[eligible].mean()))
    (OUT/"counterfactual.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__ == "__main__":
    main()
