"""Compare matched counterfactual and logged transitions for prerequisite induction."""
import json
from pathlib import Path
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from craftax.craftax_classic.constants import Achievement, Action, BlockType
from craftax.craftax_env import make_craftax_env_from_name
from experiments.scale_joint_state_edits import ORIGINAL, OUT as PRIOR, read
from models.achievement_prerequisites import AchievementRules, facing, facing_coordinates, outcomes, tests
from models.joint_state_edits import JointStateEditProgram

OUT = PRIOR.parent/"counterexample_prerequisites_v1"
DIAMOND = Achievement.COLLECT_DIAMOND.value


def take(s, ix):
    return {k:v[ix] for k,v in s.items()}


def stack(states):
    return {k:np.concatenate([s[k] for s in states]) for k in states[0]}


def combine(parts):
    return tuple(np.concatenate(cols) for cols in zip(*parts))


def load_logs(paths, budget=None):
    examples, sources = [], []
    for p in paths:
        old, actions, new = read([p])
        if budget is not None:
            n = min(budget,len(actions))
            old, actions, new = take(old,slice(n)), actions[:n], take(new,slice(n))
            budget -= n
        names,x = tests(old,actions)
        y = outcomes(old,new)
        examples.append((x,old["achievements"],y))
        if y[:,-1].any():
            sources.append(take(old,np.flatnonzero(y[:,-1])))
        if budget == 0:
            break
    return names, combine(examples), stack(sources) if sources else None


def sampled(paths, per_world, seed):
    rng = np.random.default_rng(seed)
    states = []
    for p in paths:
        s,a,_ = read([p])
        states.append(take(s,np.sort(rng.choice(len(a),per_world,replace=False))))
    return stack(states)


class Oracle:
    def __init__(self):
        env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1",False)
        _,schema = jax.eval_shape(lambda k:env.reset(k,env.default_params),jax.random.PRNGKey(0))
        fields,self.tree = jax.tree_util.tree_flatten_with_path(schema)
        self.names = ["/".join(seg.name for seg in path) for path,_ in fields]
        self.step = jax.jit(jax.vmap(lambda k,s,a:env.step(k,s,a,env.default_params)[1]))
        self.base = JointStateEditProgram(json.loads((PRIOR/"program_100000.json").read_text()))

    def label(self, states, indices, actions, keys, baseline=False):
        ex, bp = [], []
        for i in range(0,len(indices),128):
            rows = slice(i,i+128)
            s, a = take(states,indices[rows]),actions[rows]
            nxt = self.step(keys[rows],self.tree.unflatten([s[k] for k in self.names]),a)
            truth = dict(zip(self.names,map(np.asarray,jax.tree_util.tree_leaves(nxt))))
            ex.append((tests(s,a)[1],s["achievements"],outcomes(s,truth)))
            if baseline:
                bp.append(outcomes(s,self.base.predict_batch(s,a)))
        return combine(ex), np.concatenate(bp) if bp else None

    def branches(self, s, seed):
        n = len(s["timestep"])
        rows = np.repeat(np.arange(n),17)
        keys = np.asarray(jax.random.split(jax.random.PRNGKey(seed),n))[rows]
        return self.label(s,rows,np.tile(np.arange(17,dtype=np.int32),n),keys,True)


def probe_tools(oracle, s):
    fields = [k for k in sorted(s) if k.startswith("inventory/")]
    origins, edits = [], []
    for i in range(len(s["timestep"])):
        origins.append(i)
        edits.append(None)
        for k in fields:
            if s[k][i]>0:
                origins.append(i)
                edits.append(k)
    clone = take(s,origins)
    for i,k in enumerate(edits):
        if k is not None:
            clone[k][i] = 0
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(620330),len(s["timestep"])))[origins]
    queries,_ = oracle.label(clone,np.arange(len(edits)),np.full(len(edits),Action.DO.value,np.int32),keys)
    return queries


def probe_action_and_tile(oracle, s):
    # One-factor interventions around each observed success. The learner sees
    # the same generic inputs as in the natural-data arms.
    variants = [(a,None) for a in range(17) if a != Action.DO.value]
    # Try each other tile ID with the recorded interaction and inventory.
    variants += [(Action.DO.value,t) for t in range(1,17) if t != BlockType.DIAMOND.value]
    src = np.repeat(np.arange(len(s["timestep"])),len(variants))
    clone = take(s,src)
    y,x = facing_coordinates(clone)
    variants = variants * len(s["timestep"])
    actions = np.array([a for a,_ in variants],np.int32)
    for i,(_,tile) in enumerate(variants):
        if tile is not None:
            clone["map"][i,y[i],x[i]] = tile
    keys = np.asarray(jax.random.split(jax.random.PRNGKey(620330),len(s["timestep"])))[src]
    data,_ = oracle.label(clone,np.arange(len(src)),actions,keys)
    return data


def challenge(oracle,s):
    eligible = np.flatnonzero(~s["is_sleeping"] & ~facing(s,"mob_map") & (facing(s,"map") >= 0) & (s["inventory/diamond"]<9))
    chosen = np.random.default_rng(620333).choice(eligible,256,replace=False)
    # 2 tile identities x 2 actions x 2 tool values; tool is the last varying factor.
    src = np.repeat(chosen,8)
    clone = take(s,src)
    bits = np.arange(len(src)) % 8
    clone["achievements"][:,DIAMOND] = False
    clone["inventory/iron_pickaxe"][:] = bits%2
    y,x = facing_coordinates(clone)
    clone["map"][np.arange(len(bits)),y,x] = np.where(bits//4,BlockType.DIAMOND.value,BlockType.STONE.value)
    a = np.where((bits//2)%2, Action.DO.value,Action.NOOP.value).astype(np.int32)
    keys = np.repeat(np.asarray(jax.random.split(jax.random.PRNGKey(620334),len(chosen))),8,axis=0)
    data,bp = oracle.label(clone,np.arange(len(src)),a,keys,True)
    return data,bp


def metrics(truth, pred):
    actual = truth[:,:22].sum(axis=1)
    guesses = pred[:,:22].sum(axis=1)
    tp = int(np.sum((actual>0) & (guesses>0)))
    out = dict(branches=len(actual),true_gain=int(np.sum(actual>0)),pred_gain=int(np.sum(guesses>0)),
               tp=tp,fp=int(np.sum((actual==0)&(guesses>0))),
               bit_tp=int(np.sum(truth[:,:22]&pred[:,:22])),bit_calls=int(guesses.sum()),
               bit_positives=int(actual.sum()))
    actual, guesses = actual.reshape(-1,17),guesses.reshape(-1,17)
    eligible = actual.max(axis=1)>actual.min(axis=1)
    best = guesses == guesses.max(axis=1,keepdims=True)
    optimal = actual == actual.max(axis=1,keepdims=True)
    out.update(eligible=int(eligible.sum()),rank=float(((best & optimal).sum(axis=1)/best.sum(axis=1))[eligible].mean()),
               uniform=float(optimal[eligible].mean()))
    return out


def main():
    OUT.mkdir(exist_ok=True)
    fit = json.loads((PRIOR/"fit_100000.json").read_text())
    original = {p.stem:p for p in (ORIGINAL/"episodes/train").glob("*.npz")}
    pool = {p.stem:p for p in (PRIOR/"train").glob("*.npz")}
    training = [({**original,**pool})[k] for k in fit["seeds"]]
    repair = sorted((PRIOR/"fresh").glob("*.npz"))
    holdout = sorted(p for k,p in pool.items() if k not in fit["seeds"])
    assert len(holdout)==28 and len(repair)==32
    assert len({p.stem for p in training+repair+holdout})==len(training+repair+holdout)
    names, base, mined = load_logs(training,100000)
    _, passive,_ = load_logs(repair)
    print("Loaded 100k training rows and",len(mined["timestep"]),"mining examples",flush=True)
    oracle = Oracle()
    repair_s = sampled(repair,16,527999)
    active,old_calls = oracle.branches(repair_s,527998)
    original_fp = old_calls[:,:22].any(axis=1) & ~active[2][:,:22].any(axis=1)
    assert original_fp.sum()==408
    probes = probe_tools(oracle,mined)
    action_tile = probe_action_and_tile(oracle,mined)
    test_s = sampled(holdout,48,620331)
    test,bp = oracle.branches(test_s,620332)
    ch,cp = challenge(oracle,test_s)
    rng = np.random.default_rng(620335)
    order = rng.permutation(len(passive[0]))
    n = len(active[0])
    extra = len(probes[0])
    assert n+extra <= len(order)
    ordinary = tuple(v[order[:n]] for v in passive)
    extra_ordinary = tuple(v[order[n:n+extra]] for v in passive)
    total_extra = extra + len(action_tile[0])
    assert n+total_extra <= len(order)
    all_extra_ordinary = tuple(v[order[n:n+total_extra]] for v in passive)
    sets = {"observational":[base], "ordinary":[base,ordinary], "branches":[base,active],
            "branches_extra_ordinary":[base,active,extra_ordinary], "branches_tool_probes":[base,active,probes],
            "branches_all_extra_ordinary":[base,active,all_extra_ordinary],
            "branches_all_probes":[base,active,probes,action_tile]}
    report=dict(train_worlds=fit["seeds"],repair_worlds=[p.stem for p in repair],test_worlds=[p.stem for p in holdout],
                ordinary_extra=n,tool_probes=extra,action_tile_probes=len(action_tile[0]),mining_demos=len(mined["timestep"]),models={})
    for name in ["original_joint",*sets]:
        if name=="original_joint":
            pred,repair_pred,probe_pred=bp,old_calls,cp
        else:
            data = combine(sets[name])
            model = AchievementRules.fit(names,*data)
            path = OUT/(name+".json")
            path.write_text(json.dumps(model.code,separators=(",",":"))+"\n")
            loaded = AchievementRules(json.loads(path.read_text()))
            pred,repair_pred,probe_pred = [loaded.apply(d[0],d[1]) for d in [test,active,ch]]
        detail = metrics(test[2],pred)
        detail["repair_fp_rejected"] = int(np.sum(original_fp & ~repair_pred[:,:22].any(axis=1)))
        detail["challenge"] = {}
        for col,label in [(DIAMOND,"diamond_achievement"),(-1,"diamond_inventory_and_tile")]:
            true,guess=ch[2][:,col],probe_pred[:,col]
            assert true.sum()==256 and true.reshape(-1,8)[:,7].all()
            detail["challenge"][label]=dict(tp=int(np.sum(true&guess)),fp=int(np.sum(~true&guess)),
                correct_by_condition=(guess==true).reshape(-1,8).sum(axis=0).tolist())
        report["models"][name] = detail
        print(name,detail,flush=True)
    (OUT/"scores.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    main()
