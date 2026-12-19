"""Fit nested data budgets, score one-step successors and open-loop action sequences."""
import argparse
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.fit_state_edit_program import OUT as ORIGINAL, counts, read, summarize
from models.induced_state_edits import StateEditProgram
from models.joint_state_edits import JointStateEditProgram

OUT = ORIGINAL.parent / "induced_joint_state_edits_100k"
BUDGETS = (5711, 25000, 100000)


def fit(budget):
    if budget == 5711:
        return
    files = sorted((ORIGINAL/"episodes/train").glob("*.npz")) + sorted((OUT/"train").glob("*.npz"))
    chosen, count = [], 0
    for path in files:
        chosen.append(path)
        with np.load(path) as f:
            count += len(f["actions"])
        if count >= budget:
            break
    if count < budget:
        raise ValueError(f"Only {count} training transitions available")
    t = monotonic()
    old, act, new = read(chosen)
    old = {k:v[:budget] for k,v in old.items()}
    new = {k:v[:budget] for k,v in new.items()}
    act = act[:budget]
    print("fitting independent", budget, "worlds", len(chosen), flush=True)
    base = StateEditProgram.fit(old, act, new)
    print("fitting joint", budget, "after", round(monotonic()-t), "seconds", flush=True)
    model = JointStateEditProgram.fit(base, old, act, new)
    (OUT/f"program_{budget}.json").write_text(json.dumps(model.code,separators=(",",":"))+"\n")
    metadata = dict(transitions=len(act), seeds=[p.stem for p in chosen], last_world_unused=count-budget,
                    action_counts=np.bincount(act,minlength=17).tolist())
    (OUT/f"fit_{budget}.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print("fit complete", budget, round(monotonic()-t), "seconds", flush=True)


def renderer():
    import jax
    from craftax.craftax_env import make_craftax_env_from_name
    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", False)
    _, schema = jax.eval_shape(lambda k:env.reset(k,env.default_params), jax.random.PRNGKey(0))
    paths, tree = jax.tree_util.tree_flatten_with_path(schema)
    names = ["/".join(seg.name for seg in path) for path,_ in paths]
    render = jax.jit(jax.vmap(env.get_obs))

    def observe(state):
        n = len(state[names[0]])
        out = []
        for i in range(0,n,128):
            ix = np.minimum(np.arange(i,i+128),n-1)
            batch = tree.unflatten([state[k][ix] for k in names])
            out.append(np.asarray(render(batch))[:min(128,n-i)])
        return np.concatenate(out)
    return observe


def subset(state, ix):
    return {k:v[ix] for k,v in state.items()}


def equal(a,b,keys):
    return np.logical_and.reduce([(a[k]==b[k]).reshape(len(a[k]),-1).all(axis=1) for k in keys])


def metrics(start, act, new, pred, obs_start, obs_true, obs_pred):
    raw = summarize(start,act,new,pred)
    public = counts(obs_start,obs_true,obs_pred)
    public["edit_f1"] = 2*public["correct_edits"]/max(1,public["true_edits"]+public["predicted_edits"])
    inv = [k for k in new if k.startswith("inventory/")]
    coupled = ~equal(start,new,inv) & ~equal(start,new,["map"])
    mechanics = equal(new,pred,[*inv,"map","achievements"])
    raw.update(public=public, mechanics_exact=int(mechanics.sum()), coupled=int(coupled.sum()),
               coupled_exact=int(np.sum(mechanics & coupled)))
    return raw


def evaluate(budget, panel):
    OUT.mkdir(exist_ok=True)
    files = sorted(((ORIGINAL/"episodes/test") if panel=="original" else (OUT/"fresh")).glob("*.npz"))
    assert len(files) == (12 if panel=="original" else 32)
    train_seeds = (json.loads((OUT/f"fit_{budget}.json").read_text())["seeds"] if budget != 5711
                   else [p.stem for p in (ORIGINAL/"episodes/train").glob("*.npz")])
    assert not set(train_seeds) & {p.stem for p in files}
    path = OUT/f"program_{budget}.json" if budget != 5711 else ORIGINAL.parent/"induced_joint_state_edits_v1/program.json"
    joint = JointStateEditProgram(json.loads(path.read_text()))
    old, act, new = read(files)
    starts, offset = [], 0
    for p in files:
        with np.load(p) as f:
            n = len(f["actions"])
        starts.extend(range(offset, offset+n-15, 16))
        offset += n
    starts = np.asarray(starts)
    observe = renderer()
    visible_old, visible_new = observe(old), observe(new)
    report = dict(worlds=[p.stem for p in files], budget=budget, single_step={}, open_loop={})
    for name, model in [("copy",None),("independent",joint.background),("joint",joint)]:
        pred = old if model is None else model.predict_batch(old,act)
        report["single_step"][name] = metrics(old,act,new,pred,visible_old,visible_new,
                                               visible_old if model is None else observe(pred))
    # Start once from truth. Every subsequent simulated action reads the last prediction.
    # Consecutive windows never cross an episode boundary, and all horizons use the same starts.
    start = subset(old,starts)
    for name, model in [("joint",joint),("copy",None)]:
        pred = start
        for h in range(1,17):
            ix = starts+h-1
            if model is not None:
                pred = model.predict_batch(pred,act[ix])
            if h in (1,3,8,16):
                report["open_loop"].setdefault(name,{})[h] = metrics(
                    start,act[ix],subset(new,ix),pred,visible_old[starts],visible_new[ix],
                    observe(pred) if model is not None else visible_old[starts])
    (OUT/f"eval_{panel}_{budget}.json").write_text(json.dumps(report,indent=2)+"\n")
    score = report["single_step"]["joint"]
    print(panel, budget, "coupled", score["coupled_exact"], "/", score["coupled"],
          "public exact", score["public"]["exact"], "/", len(act), flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation",choices=["fit","eval"])
    parser.add_argument("budget",type=int,choices=BUDGETS)
    parser.add_argument("--panel",choices=["fresh","original"],default="fresh")
    args=parser.parse_args()
    if args.operation=="fit":
        fit(args.budget)
    else:
        evaluate(args.budget,args.panel)
