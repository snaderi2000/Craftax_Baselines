"""Evaluate keyed lookahead with frozen recurrent PPO, using replenished lanes."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Achievement, BlockType
from craftax.craftax_env import make_craftax_env_from_name

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluate_reward_shaped_ppo import load_frozen_params, select_policy_actions
from models.craftax_transition_program import ClassicTransitionProgram
from models.ppo_lookahead import make_greedy_rollout_search, make_three_step_search, select_planner_action
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from symbolic_map_memory import simulator_state
from symbolic_motion_inputs import with_motion_inputs

STUDY = ROOT / "concept_mapping/runs/ppo_100m_keyed_lookahead"
BASE = ROOT / "concept_mapping/runs/mechanics_oracle_100m/seed50/control/gru"
EVENTS = [Achievement.COLLECT_DRINK.value, Achievement.MAKE_IRON_PICKAXE.value,
          Achievement.COLLECT_DIAMOND.value]
INTERFACE_COUNTS = (
    "sampled_outside_candidates", "sampled_strictly_inferior", "sampled_proposals_changed",
    "executed_outside_candidates", "first_edges_checked", "all_root_scores_equal",
)


def edge_count(geometry, width):
    return 13 * width if geometry == "rollout13" else width + width**2 + width**3


def dump(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def starts(env, cfg, ids, seed, width=2):
    n = len(ids)
    keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(seed), i))(ids)
    split = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
    obs, state = jax.vmap(env.reset, in_axes=(0, None))(split[:, 0], env.default_params)
    z = jnp.zeros(n, jnp.int32)
    return dict(obs=obs, state=state, hidden=initialize_recurrent_carry(n, cfg),
                keys=split[:, 1], finished=jnp.zeros(n, bool), length=z, score=z.astype(jnp.float32),
                ach=jnp.zeros((n,len(Achievement)),bool), first=jnp.full((n,len(EVENTS)),-1,jnp.int32),
                lava=jnp.zeros(n,bool), death=jnp.zeros(n,bool), timeout=jnp.zeros(n,bool),
                rank_counts=jnp.zeros((n,width),jnp.int32), ties=z, mismatch=z,
                interface_counts=jnp.zeros((n,len(INTERFACE_COUNTS)),jnp.int32),
                wider_gains=jnp.zeros((n,width-2),jnp.int32),
                second_delta=z.astype(jnp.float32), best_delta=z.astype(jnp.float32)), split[:, 0]


def make_chunk(env, symbolic_env, net, params, cfg, ticks, *, reward_only=False, width=2,
               geometry="tree3", interface="hard"):
    if geometry == "rollout13":
        choose = make_greedy_rollout_search(symbolic_env, net, cfg["GAMMA"], width=width)
    else:
        choose = make_three_step_search(symbolic_env, net, cfg["GAMMA"], bootstrap=not reward_only, width=width)
    vstep = jax.vmap(env.step, in_axes=(0, 0, 0, None))

    def advance(_, c):
        live = ~c["finished"]
        split = jax.vmap(lambda k: jax.random.split(k, 3))(c["keys"])
        hidden, dist, _ = net.apply(params, c["hidden"], (c["obs"][None], c["finished"][None]))
        _, diag = choose(params, c["state"], hidden, dist.logits[0], c["keys"])
        proposal = select_policy_actions(dist.logits[0], split[:,1], temperature=1.)
        act, proposal_tested, proposal_worse = select_planner_action(diag, proposal, interface)
        obs, state, reward, done, _ = vstep(split[:, 2], c["state"], act, env.default_params)
        raw = simulator_state(state)
        tile = raw.map[jnp.arange(len(live)),raw.player_position[:,0],raw.player_position[:,1]]
        length = c["length"] + live
        first = jnp.where(live[:,None] & (c["first"] < 0) & raw.achievements[:,EVENTS],
                          length[:,None], c["first"])
        scores = diag["root_scores"]
        best = diag["best_score"]
        tied = (scores == best[:,None]).sum(axis=1) > 1
        ranks = diag["root_actions"] == act[:,None]
        checked = ranks.any(axis=1)
        executed_rank = ranks.argmax(axis=1)
        new_counts = jnp.stack([
            ~proposal_tested, proposal_worse, act != proposal, ~checked, checked,
            (scores == best[:,None]).all(axis=1),
        ], axis=1)
        second_gain = jnp.maximum(scores[:,1] - scores[:,0], 0)
        # C-order axes give the action rank at each level (smallest rank first).
        wider_gains = c["wider_gains"]
        if width > 2:
            if geometry == "tree3":
                tree = diag["leaf_scores"].reshape((-1,width,width,width))
                restricted = jnp.stack([tree[:,:k,:k,:k].max(axis=(1,2,3)) for k in range(2,width)], axis=1)
            else:
                restricted = jnp.stack([scores[:,:k].max(axis=1) for k in range(2,width)], axis=1)
            wider_gains = wider_gains + (live[:,None] & (best[:,None] > restricted))
        row = jnp.arange(len(live))
        mismatch = checked & ((diag["root_rewards"][row,executed_rank] != reward)
                              | (diag["root_dones"][row,executed_rank] != done))
        return dict(obs=obs, state=state, hidden=hidden, keys=split[:,0], finished=c["finished"] | done,
                    score=c["score"]+jnp.where(live,reward,0), length=length, first=first,
                    ach=jnp.where(live[:,None],raw.achievements,c["ach"]),
                    lava=c["lava"] | (live & done & (tile==BlockType.LAVA.value)),
                    death=c["death"] | (live & done & (tile!=BlockType.LAVA.value) & (raw.player_health<=0)),
                    timeout=c["timeout"] | (live & done & (tile!=BlockType.LAVA.value) & (raw.player_health>0)),
                    rank_counts=c["rank_counts"]+(live[:,None] & ranks), ties=c["ties"]+(live & tied),
                    interface_counts=c["interface_counts"]+(live[:,None] & new_counts),
                    wider_gains=wider_gains,
                    mismatch=c["mismatch"]+(live & mismatch),
                    second_delta=c["second_delta"]+jnp.where(live,second_gain,0),
                    best_delta=c["best_delta"]+jnp.where(live,best-scores[:,0],0))

    return jax.jit(lambda carry: jax.lax.fori_loop(0, ticks, advance, carry))


@jax.jit
def refill(current, initial, reset, indices, empty):
    def one(old, new):
        mask = reset.reshape((len(reset),) + (1,) * (old.ndim-1))
        return jnp.where(mask, new[indices], old)
    result = jax.tree_util.tree_map(one, current, initial)
    result["finished"] = result["finished"] | empty
    return result


def report_rows(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda x: int(x["episode"])))
    temp.replace(path)


def base_summary(rows, seed, checkpoint, width=2):
    rank_counts = [sum(int(r[f"search_rank_{i}_actions"]) for r in rows) for i in range(1,width+1)]
    counts = {name:sum(int(r[name]) for r in rows) for name in INTERFACE_COUNTS if name in rows[0]}
    return dict(episodes=len(rows), evaluation_seed=seed, checkpoint=str(checkpoint), **counts,
                training_steps=int(checkpoint.name), mean_original_return=float(np.mean([float(r["original_return"]) for r in rows])),
                mean_achievements=float(np.mean([sum(int(r[a.name.lower()]) for a in Achievement) for r in rows])),
                all_22_success_pct=100*np.mean([str(r["all_22"])=="True" for r in rows]),
                achievement_success_pct={a.name.lower():100*np.mean([int(r[a.name.lower()]) for r in rows]) for a in Achievement},
                active_transitions=sum(int(r["length"]) for r in rows),
                search_width=width, search_rank_counts=rank_counts,
                better_than_restricted_actions={f"top_{k}":sum(int(r[f"search_better_than_top_{k}"]) for r in rows)
                                                for k in range(2,width)},
                search_second_actions=sum(int(r["search_second_actions"]) for r in rows),
                search_ties=sum(int(r["search_ties"]) for r in rows),
                first_edge_mismatches=sum(int(r["first_edge_mismatches"]) for r in rows))


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/"summary.json").exists() or (out/"episodes.csv").exists():
        raise FileExistsError(out)
    cfg_path = BASE/"inference_config.json"
    cfg = json.loads(cfg_path.read_text())
    assert cfg["RECURRENT"] and cfg["MOTION_INPUTS"] and cfg["MECHANICS_GUIDANCE"]=="none"
    cp=Path(json.loads((BASE/"progress.json").read_text())["final_checkpoint"]).resolve()
    if int(cp.name)!=100007936 or cfg["GAMMA"]!=.99: raise ValueError("Unexpected checkpoint or gamma")
    live_env = with_motion_inputs(make_craftax_env_from_name(cfg["ENV_NAME"], False), cfg)
    net = ActorCriticRNN(17,cfg)
    params = load_frozen_params(cp)
    key = jax.random.PRNGKey(92741)
    _, example = live_env.reset(key,live_env.default_params)

    def source(k, state, action):
        return live_env.step(k,state,action,live_env.default_params)

    program = ClassicTransitionProgram.from_function(source,key,example,jnp.int32(0))
    symbolic = SimpleNamespace(default_params=live_env.default_params,
                               step=lambda k,s,a,_p: program.run(k,s,a))
    implementation = {f:sha256(ROOT/f) for f in ("experiments/evaluate_recurrent_lookahead.py",
        "models/ppo_lookahead.py","models/craftax_transition_program.py","symbolic_motion_inputs.py",
        "ppo_rnn_og.py","evaluate_reward_shaped_ppo.py")}
    width=args.width
    edges=edge_count(args.geometry,width)
    tree=(f"top-{width} at each of 3 levels; {edges} model steps and {width**3} leaves"
          if args.geometry=="tree3" else f"top-{width} first moves followed by 12 greedy moves; {edges} model steps")
    metadata=dict(seed=args.seed, start=args.start, episodes=args.episodes, batch=args.batch, chunk=args.chunk,
                  checkpoint=str(cp), checkpoint_config_sha256=sha256(cfg_path), sources=implementation,
                  key_aware=True, search_width=width,
                  tree=tree, geometry=args.geometry, interface=args.interface,
                  search_tie_definition="Two or more root actions share the maximum branch score",
                  critic_bootstrap=not args.reward_only,
                  engine="closed JAX program for no-autoreset Classic plus the standard motion wrapper; factual step uses live env",
                  program_stats=program.inventory(), gamma=cfg["GAMMA"], platform=jax.default_backend(),
                  hardware=str(jax.devices()[0].device_kind),physical_gpu=os.environ.get("CUDA_VISIBLE_DEVICES"))
    dump(out/"metadata.json",metadata)
    began=time.perf_counter()
    ids=np.arange(args.start,args.start+args.episodes)
    initial,reset_keys=jax.jit(lambda a: starts(live_env,cfg,a,args.seed,width))(jnp.asarray(ids))
    hashes=[hashlib.sha256(row.tobytes()).hexdigest() for row in np.asarray(initial["obs"])]
    reset_keys=np.asarray(reset_keys)
    b=min(args.batch,len(ids)); active=np.arange(b)
    carry=jax.tree_util.tree_map(lambda x:x[:b],initial)
    rollout=make_chunk(live_env,symbolic,net,params,cfg,args.chunk,reward_only=args.reward_only,width=width,
                       geometry=args.geometry,interface=args.interface)
    print("Lowering keyed search",flush=True)
    run_compiled=rollout.lower(carry).compile()
    compile_seconds=time.perf_counter()-began
    print(f"Compiled and initialized in {compile_seconds:.2f}s",flush=True)
    rows=[]; executed=0; cursor=b; reported=0
    while len(rows)<len(ids):
        carry=run_compiled(carry)
        exits=(active>=0)&np.asarray(carry["finished"])
        executed+=args.chunk*b
        if not exits.any():continue
        stats=jax.device_get({k:v for k,v in carry.items() if k not in ("obs","state","hidden","keys")})
        for lane in np.flatnonzero(exits):
            idx=active[lane]; times=stats["first"][lane]; ach=stats["ach"][lane]
            row=dict(episode=int(ids[idx]),initial_observation_sha256=hashes[idx],
                     reset_key_0=int(reset_keys[idx,0]),reset_key_1=int(reset_keys[idx,1]),
                     original_return=float(stats["score"][lane]),shaped_return=float(stats["score"][lane]),
                     length=int(stats["length"][lane]),terminated=True,all_22=bool(ach.all()),
                     lava=bool(stats["lava"][lane]),nonlava_death=bool(stats["death"][lane]),timeout=bool(stats["timeout"][lane]),
                     first_drink_step=int(times[0]) if times[0]>=0 else None,
                     first_iron_pickaxe_step=int(times[1]) if times[1]>=0 else None,
                     first_diamond_step=int(times[2]) if times[2]>=0 else None,
                     search_second_actions=int(stats["rank_counts"][lane,1]),search_ties=int(stats["ties"][lane]),
                     first_edge_mismatches=int(stats["mismatch"][lane]),sum_second_advantage=float(stats["second_delta"][lane]),
                     sum_best_advantage=float(stats["best_delta"][lane]),
                     **{name:int(v) for name,v in zip(INTERFACE_COUNTS,stats["interface_counts"][lane])},
                     **{f"search_rank_{i+1}_actions":int(n) for i,n in enumerate(stats["rank_counts"][lane])},
                     **{f"search_better_than_top_{k}":int(stats["wider_gains"][lane,k-2]) for k in range(2,width)},
                     **{a.name.lower():int(ach[a.value]) for a in Achievement})
            if (row["first_edge_mismatches"] or row["length"]>10000
                    or sum(stats["rank_counts"][lane])!=row["first_edges_checked"]
                    or row["first_edges_checked"]+row["executed_outside_candidates"]!=row["length"]):
                raise AssertionError(row)
            rows.append(row)
            active[lane]=cursor if cursor<len(ids) else -1
            if cursor<len(ids):cursor+=1
        if len(rows)>=reported+16 or len(rows)==len(ids):
            report_rows(out/"episodes.csv",rows)
            dump(out/"progress.json",dict(completed=len(rows), target=len(ids), elapsed_seconds=time.perf_counter()-began))
            print(f"{len(rows)}/{len(ids)}",flush=True)
            reported=len(rows)
        if len(rows)<len(ids):
            carry=refill(carry,initial,jnp.asarray(exits),jnp.asarray(np.maximum(active,0)),jnp.asarray(active<0))
    summary=base_summary(rows,args.seed,cp,width)
    summary.update(elapsed_seconds=time.perf_counter()-began,compile_initialization_seconds=compile_seconds,
                   critic_bootstrap=not args.reward_only, geometry=args.geometry, interface=args.interface,
                   executed_decision_lanes=executed,executed_imagined_steps=edges*executed,
                   active_imagined_steps=edges*summary["active_transitions"])
    dump(out/"summary.json",summary)
    print(json.dumps(summary),flush=True)


def merge(args):
    rows=[]; summaries=[]; seeds=set(); checkpoints=set()
    for path in args.merge:
        summary=json.loads((path/"summary.json").read_text())
        if summary.get("critic_bootstrap",True) != (not args.reward_only):
            raise ValueError("Cannot combine shards with different search objectives")
        if summary.get("search_width",2) != args.width:
            raise ValueError(f"Search width mismatch in {path}")
        if summary.get("geometry","tree3")!=args.geometry or summary.get("interface","hard")!=args.interface:
            raise ValueError(f"Planner geometry or interface mismatch in {path}")
        summaries.append(summary)
        seeds.add(summary["evaluation_seed"]);checkpoints.add(summary["checkpoint"])
        with (path/"episodes.csv").open() as stream: shard=list(csv.DictReader(stream))
        if len(shard)!=summary["episodes"]:
            raise ValueError(f"Unexpected episode count in {path}")
        for row in shard:
            # The original top-2 evaluator recorded the equivalent binary choice.
            if args.width==2 and "search_rank_2_actions" not in row:
                row["search_rank_1_actions"]=int(row["length"])-int(row["search_second_actions"])
                row["search_rank_2_actions"]=row["search_second_actions"]
                row["sum_best_advantage"]=row["sum_second_advantage"]
            counts = [int(row[f"search_rank_{i}_actions"]) for i in range(1,args.width+1)]
            if (sum(counts)+int(row.get("executed_outside_candidates",0))!=int(row["length"])
                    or min(counts)<0 or counts[1]!=int(row["search_second_actions"])):
                raise ValueError(f"Invalid action-rank counts in {path} episode {row['episode']}")
            if int(row["first_edge_mismatches"]):
                raise ValueError(f"Simulated reward or terminal flag mismatch in {path} episode {row['episode']}")
        rows.extend(shard)
    if len(seeds)!=1 or len(checkpoints)!=1 or sorted(int(r["episode"]) for r in rows)!=list(range(args.start,args.start+args.episodes)):
        raise ValueError("Incomplete or inconsistent shards")
    if len(set(r["initial_observation_sha256"] for r in rows))!=len(rows):
        raise AssertionError("Duplicate start observations")
    args.out.mkdir(parents=True, exist_ok=True)
    report_rows(args.out/"episodes.csv",rows)
    result=base_summary(rows,seeds.pop(),Path(checkpoints.pop()),args.width)
    edges=edge_count(args.geometry,args.width)
    result.update(geometry=args.geometry, interface=args.interface, critic_bootstrap=not args.reward_only,
                  shards=[str(p) for p in args.merge],executed_imagined_steps=sum(s["executed_imagined_steps"] for s in summaries),
                  active_imagined_steps=edges*result["active_transitions"])
    dump(args.out/"summary.json",result)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--start",type=int,default=0)
    p.add_argument("--episodes",type=int,default=512)
    p.add_argument("--batch",type=int)
    p.add_argument("--width",type=int,default=2,choices=(2,3,4),help="Number of top-policy actions expanded at every node")
    p.add_argument("--geometry",choices=("tree3","rollout13"),default="tree3")
    p.add_argument("--interface",choices=("hard","advice"),default="hard")
    p.add_argument("--chunk",type=int,default=32)
    p.add_argument("--seed",type=int,default=29112953)
    p.add_argument("--reward-only", action="store_true",help="Rank paths by three-step discounted game rewards and omit the leaf critic")
    p.add_argument("--merge",type=Path,nargs="+")
    args=p.parse_args()
    if args.batch is None: args.batch={2:32,3:16,4:8}[args.width]
    if min(args.episodes,args.batch,args.chunk)<1: p.error("Positive episode count, batch and chunk required")
    if not args.reward_only and (args.geometry!="tree3" or args.interface!="hard"):
        p.error("The new planner interfaces require --reward-only")
    merge(args) if args.merge else run(args)
