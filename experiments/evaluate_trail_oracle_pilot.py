"""Frozen 30.35B trail policy with paired keyed search over all first actions."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "concept_mapping/runs/v3_trail_30p25b_sleep_actor_100m"
SRC = RUN / "src"
OUT = ROOT / "concept_mapping/runs/trail_30p35b_frozen_oracle_pilot"
sys.path.insert(0,str(SRC))
from craftax.craftax_classic.constants import BlockType
from craftax.craftax_env import make_craftax_env_from_name
from evaluate_reward_shaped_ppo import select_policy_actions
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from symbolic_map_memory import simulator_state, with_map_memory
from symbolic_motion_inputs import with_motion_inputs

# Load the shared exact program without shadowing the policy snapshot's models package.
spec = importlib.util.spec_from_file_location("pilot_exact_program", ROOT/"models/craftax_transition_program.py")
wm = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = wm
spec.loader.exec_module(wm)
SEED = 12015183
TICKS = 64
HORIZONS = {"control":0, "search":1, "search5":5, "search5_value":5, "search10":10, "search5_pairs":5, "search5_greedy":5, "search5_safety":5, "search5_achievement":5}


def ablation_scores(mode, gains, died, proposal):
    if mode=="search5_safety":
        return (~died).astype(jnp.int32)
    if mode!="search5_achievement":
        raise ValueError(f"Unknown override rule: {mode}")
    # Leave the proposal eligible, even if fatal. A rescue alone cannot trigger
    # this arm; a surviving alternative must earn strictly more achievements.
    is_proposal=jnp.arange(gains.shape[1])[None,:]==proposal[:,None]
    return jnp.where(~died | is_proposal,gains,-1)


def evaluate(mode, start, count, batch, out=OUT, seed=SEED, audit_veto=False):
    if audit_veto and mode!="search5_safety":
        raise ValueError("The counterfactual audit requires search5_safety")
    folder = out/f"{mode}_{start}_{count}"
    folder.mkdir(parents=True,exist_ok=True)
    cfgfile = RUN/"control/gru/inference_config.json"
    cfg = json.loads(cfgfile.read_text())
    reference = json.loads((RUN/"control/gru/evaluation_wallclock/summary.json").read_text())
    cp = Path(reference["checkpoint"])
    assert cp.name=="30350245888" and reference["temperature"]==1 and cfg["DEATH_PENALTY"]==4
    with ocp.PyTreeCheckpointer() as ckptr:
        sharding=jax.sharding.SingleDeviceSharding(jax.local_devices()[0])
        payload=str(cp/"default")
        restore=jax.tree_util.tree_map(lambda _:ocp.ArrayRestoreArgs(sharding=sharding),ckptr.metadata(payload))
        params=ckptr.restore(payload,restore_args=restore)["params"]
    raw_env = make_craftax_env_from_name(cfg["ENV_NAME"],False)
    env = with_motion_inputs(with_map_memory(raw_env,cfg),cfg)
    net = ActorCriticRNN(17,cfg)
    key=jax.random.PRNGKey(0)
    _,example=raw_env.reset(key,raw_env.default_params)
    program=wm.ClassicTransitionProgram.from_function(
        lambda k,s,a:raw_env.step(k,s,a,raw_env.default_params), key, example, jnp.int32(0))

    def imagined(k,s,a):
        _,nxt,_,done,_=program.run(k,s,a)
        y,x=nxt.player_position
        dead=(nxt.player_health<=0) | (nxt.map[y,x]==BlockType.LAVA.value)
        return nxt.achievements,done,dead

    branch=jax.vmap(imagined,in_axes=(None,None,0))
    horizon = HORIZONS[mode]
    ablation = mode in ("search5_safety","search5_achievement")
    if horizon > 1:
        # Trace the observation wrappers too: imagined policy decisions need their
        # branch's motion, position/time, and trail memory after each model step.
        _,wrapped_example=env.reset(key,env.default_params)
        wrapped_program=wm.ClassicTransitionProgram.from_function(
            lambda k,s,a:env.step(k,s,a,env.default_params),key,wrapped_example,jnp.int32(0))
        multi_step=jax.vmap(wrapped_program.run)
        def forecast(c,hidden,ks):
            n=len(ks)
            def repeat(x):
                return jnp.repeat(x,17,axis=0)
            def advance(k,s,a,prior):
                obs,s,_,end,_=multi_step(jnp.repeat(k,len(a)//n,axis=0),s,a)
                row=jnp.arange(len(a))
                raw=simulator_state(s)
                bits=raw.achievements
                dead=(raw.player_health<=0) | (raw.map[row,raw.player_position[:,0],raw.player_position[:,1]]==BlockType.LAVA.value)
                won=bits.all(axis=1)
                score=(bits & ~prior).sum(axis=1)
                if not ablation:
                    score=score-4*(end & dead & ~won)
                return obs,s,bits,end,dead,won,score
            actions=jnp.tile(jnp.arange(17,dtype=jnp.int32),n)
            obs,state,bits,end,dead,won,score=advance(ks[:,2],jax.tree_util.tree_map(repeat,c["state"]),actions,repeat(c["bits"]))
            branch_hidden=jax.tree_util.tree_map(repeat,hidden)
            initial=(obs,state,bits,end|won,score,branch_hidden,ks[:,0],end & dead & ~won)
            first_follow=1
            if mode=="search5_pairs":
                # Every child of a given first move shares its parent's updated memory.
                h1,_,_=net.apply(params,branch_hidden,(obs[None],jnp.zeros_like(won)[None]))
                split=jax.vmap(lambda k:jax.random.split(k,3))(ks[:,0])
                second_actions=jnp.tile(jnp.arange(17,dtype=jnp.int32),n*17)
                ob2,st2,b2,e2,d2,w2,delta2=advance(
                    split[:,2],jax.tree_util.tree_map(repeat,state),second_actions,repeat(bits))
                stopped1=repeat(end|won)
                initial=(ob2,st2,b2,stopped1|e2|w2,repeat(score)+jnp.where(stopped1,0,delta2),
                         jax.tree_util.tree_map(repeat,h1),split[:,0],repeat(end & dead & ~won) | (~stopped1 & e2 & d2 & ~w2))
                first_follow=2
            def follow(_,carry):
                obs,state,prior,stopped,score,h,streams,fatal=carry
                split=jax.vmap(lambda k:jax.random.split(k,3))(streams)
                h,pi,_=net.apply(params,h,(obs[None],jnp.zeros_like(stopped)[None]))
                if mode in ("search5_pairs","search5_greedy"):
                    a=jnp.argmax(pi.logits[0],axis=-1).astype(jnp.int32)
                else:
                    a=select_policy_actions(pi.logits[0],repeat(split[:,1]),1.)
                obs,state,new,end,dead,won,delta=advance(split[:,2],state,a,prior)
                return obs,state,new,stopped|end|won,score+jnp.where(stopped,0,delta),h,split[:,0],fatal | (~stopped & end & dead & ~won)
            leaf_obs,_,_,stopped,totals,leaf_hidden,_,fatal=jax.lax.fori_loop(first_follow,horizon,follow,initial)
            if mode=="search5_pairs":
                totals=totals.reshape(n,17,17).max(axis=2)
            prefix=totals.reshape(n,17)
            if mode=="search5_value":
                # leaf_hidden has processed s_4; the critic must also read s_5.
                _,_,value=net.apply(params,leaf_hidden,(leaf_obs[None],jnp.zeros_like(stopped)[None]))
                totals=totals+jnp.where(stopped,0.,cfg["GAMMA"]**5*value[0])
            return bits.reshape(n,17,22),end.reshape(n,17),dead.reshape(n,17),totals.reshape(n,17),prefix,(fatal.reshape(n,17) if ablation else None)
    def reset(ids):
        keys=jax.vmap(lambda i:jax.random.fold_in(jax.random.PRNGKey(seed),i))(ids)
        split=jax.vmap(lambda k:jax.random.split(k,2))(keys)
        obs,state=jax.vmap(env.reset,in_axes=(0,None))(split[:,0],env.default_params)
        zeros=jnp.zeros(len(ids),jnp.int32)
        return dict(**({"allow_veto":jnp.ones(len(ids),bool)} if audit_veto else {}),obs=obs,state=state,hidden=initialize_recurrent_carry(len(ids),cfg),key=split[:,1],
                    finished=zeros.astype(bool),steps=zeros,bits=jnp.zeros((len(ids),22),bool),death=zeros,
                    overrides=zeros,mismatch=zeros,checks=zeros,flat_overrides=zeros,invalid_scores=zeros,safety_changes=zeros,gain_changes=zeros,both_changes=zeros),split[:,0]

    def tick(_,c):
        live=~c["finished"]
        ks=jax.vmap(lambda k:jax.random.split(k,3))(c["key"])
        hidden,pi,_=net.apply(params,c["hidden"],(c["obs"][None],c["finished"][None]))
        logits=pi.logits[0]
        proposal=select_policy_actions(logits,ks[:,1],1.)
        row=jnp.arange(len(proposal))
        if mode=="search":
            bits,done,dead=jax.vmap(branch,in_axes=(0,0,None))(
                ks[:,2],simulator_state(c["state"]),jnp.arange(17,dtype=jnp.int32))
            wins=bits.all(axis=-1)
            gain=(bits & ~c["bits"][:,None,:]).sum(axis=-1)
            scores=gain-4*(done & dead & ~wins)
        elif horizon > 1:
            bits,done,dead,scores,prefix,fatal=forecast(c,hidden,ks)
            if ablation:
                scores=ablation_scores(mode,prefix,fatal,proposal)
        if mode!="control":
            best=scores.max(axis=1,keepdims=True)
            # Reuse policy randomness so equal-score alternatives retain their policy weights.
            alternative=select_policy_actions(jnp.where(scores==best,logits,-jnp.inf),ks[:,1],1.)
            act=jnp.where(scores[row,proposal]<best[:,0],alternative,proposal)
        else:
            act=proposal
        if audit_veto:
            act=jnp.where(c["allow_veto"],act,proposal)
        obs,state,_,end,_=jax.vmap(env.step,in_axes=(0,0,0,None))(ks[:,2],c["state"],act,env.default_params)
        raw=simulator_state(state)
        observed=raw.achievements
        tile=raw.map[row,raw.player_position[:,0],raw.player_position[:,1]]
        death_state=(raw.player_health<=0) | (tile==BlockType.LAVA.value)
        died=end & death_state
        if mode!="control":
            discrepancy=((bits[row,act]!=observed).any(axis=1) | (done[row,act]!=end)
                         | (dead[row,act]!=death_state))
        else:
            discrepancy=jnp.zeros_like(live)
        safety_change=jnp.zeros_like(live)
        gain_change=jnp.zeros_like(live)
        if ablation:
            changed=live & (proposal!=act)
            safety_change=changed & fatal[row,proposal] & ~fatal[row,act]
            gain_change=changed & (prefix[row,act]>prefix[row,proposal])
        flat_override=jnp.zeros_like(live)
        invalid=jnp.zeros_like(live)
        if mode=="search5_value":
            flat_override=(act!=proposal) & (prefix.max(axis=1)==prefix.min(axis=1))
            invalid=~jnp.isfinite(scores).all(axis=1)
        return dict(**({"allow_veto":c["allow_veto"]} if audit_veto else {}),obs=obs,state=state,hidden=hidden,key=ks[:,0],finished=c["finished"]|end|observed.all(axis=1),
                    bits=jnp.where(live[:,None],observed,c["bits"]),steps=c["steps"]+live,
                    death=jnp.where(live,died,c["death"]),overrides=c["overrides"]+(live & (act!=proposal)),
                    safety_changes=c["safety_changes"]+safety_change,gain_changes=c["gain_changes"]+gain_change,
                    both_changes=c["both_changes"]+(safety_change & gain_change),
                    flat_overrides=c["flat_overrides"]+(live & flat_override),invalid_scores=c["invalid_scores"]+(live & invalid),
                    mismatch=c["mismatch"]+(live & discrepancy),checks=c["checks"]+(live & (mode!="control")))

    ids=np.arange(start,start+count,dtype=np.int32)
    begin=time.monotonic()
    initial,keys=jax.jit(reset)(ids)
    keys=np.asarray(keys)
    b=min(batch,count)
    lane=np.arange(b)
    c=jax.tree_util.tree_map(lambda x:x[:b],initial)
    run=jax.jit(lambda c:jax.lax.fori_loop(0,TICKS,tick,c)).lower(c).compile()
    compile_s=time.monotonic()-begin
    @jax.jit
    def refill(current,reset_batch,replace,idx,exhausted):
        def select(x,y):
            return jnp.where(replace.reshape((b,)+(1,)*(x.ndim-1)),y[idx],x)
        nxt=jax.tree_util.tree_map(select,current,reset_batch)
        nxt["finished"] |= exhausted
        return nxt
    print("compiled",mode,start,round(compile_s,1),flush=True)
    def write_rows(rows, filename="episodes.csv"):
        temp=folder/(filename+".tmp")
        with temp.open("w") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(sorted(rows,key=lambda r:r["episode"]))
        temp.replace(folder/filename)

    rows=[]
    cursor=b
    while len(rows)<count:
        c=run(c)
        exits=np.asarray(c["finished"]) & (lane>=0)
        if not exits.any():
            continue
        summary=jax.device_get({k:c[k] for k in ("bits","steps","overrides","mismatch","death","checks","flat_overrides","invalid_scores","safety_changes","gain_changes","both_changes")})
        for j in np.flatnonzero(exits):
            i=lane[j]
            bits=summary["bits"][j]
            assert summary["mismatch"][j]==summary["invalid_scores"][j]==0 and 0<summary["steps"][j]<=10000
            if ablation:
                required="safety_changes" if mode=="search5_safety" else "gain_changes"
                assert summary[required][j]==summary["overrides"][j]
            rows.append(dict(episode=int(ids[i]),key0=int(keys[i,0]),key1=int(keys[i,1]),all22=int(bits.all()),
                             achievements=int(bits.sum()),steps=int(summary["steps"][j]),died=int(summary["death"][j]),
                             overrides=int(summary["overrides"][j]),checks=int(summary["checks"][j]),mismatches=int(summary["mismatch"][j]),flat_overrides=int(summary["flat_overrides"][j]),
                             **{k:int(summary[k][j]) for k in ("safety_changes","gain_changes","both_changes") if ablation}))
            lane[j]=cursor if cursor<count else -1
            if cursor<count:cursor+=1
        if mode=="search5_pairs" or ablation:
            write_rows(rows)
        (folder/"progress.json").write_text(json.dumps(dict(completed=len(rows),count=count)))
        if len(rows)<count:
            c=refill(c,initial,jnp.asarray(exits),jnp.asarray(lane.clip(0)),jnp.asarray(lane<0))
    write_rows(rows)
    if audit_veto:
        # Replay every intervened world and a predeclared sample of untouched
        # worlds, in the same executable. Only the dynamic enable bit changes.
        changed=[r["episode"]-start for r in rows if r["overrides"]]
        untouched=sorted(r["episode"]-start for r in rows if not r["overrides"])[:32]
        subset=sorted(changed+untouched)
        for enabled,filename in [(True,"repeat_veto.csv"),(False,"no_veto.csv")]:
            audit_rows=[]
            for off in range(0,len(subset),b):
                block=subset[off:off+b]
                padded=np.pad(block,(0,b-len(block)),mode="edge")
                replay=jax.tree_util.tree_map(lambda x:x[padded],initial)
                replay["allow_veto"]=jnp.full(b,enabled)
                while not bool(jnp.all(replay["finished"])):
                    replay=run(replay)
                fields=jax.device_get({k:replay[k] for k in ("bits","steps","overrides","death","mismatch")})
                for j,i in enumerate(block):
                    assert fields["mismatch"][j]==0
                    audit_rows.append(dict(episode=int(ids[i]),key0=int(keys[i,0]),key1=int(keys[i,1]),
                        all22=int(fields["bits"][j].all()),achievements=int(fields["bits"][j].sum()),
                        steps=int(fields["steps"][j]),died=int(fields["death"][j]),overrides=int(fields["overrides"][j])))
            write_rows(audit_rows,filename)
    info=dict(mode=mode,start=start,count=count,batch=batch,seed=seed,checkpoint=str(cp),
              config_sha256=hashlib.sha256(cfgfile.read_bytes()).hexdigest(),model_equations=program.inventory()["equations_including_nested"],
              enumerated_action_depth=(2 if mode=="search5_pairs" else int(mode!="control")),
              greedy_continuation=mode in ("search5_pairs","search5_greedy"),key_aware=mode!="control",search_horizon=horizon,gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),device=str(jax.devices()[0]),
              compile_init_s=compile_s,total_s=time.monotonic()-begin,wins=sum(r["all22"] for r in rows))
    (folder/"summary.json").write_text(json.dumps(info,indent=2)+"\n")
    print(info,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=tuple(HORIZONS))
    parser.add_argument("start",type=int)
    parser.add_argument("count",type=int)
    parser.add_argument("--batch",type=int,default=32)
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--seed",type=int,default=SEED)
    parser.add_argument("--audit-veto",action="store_true",help="Replay intervened worlds with a runtime veto switch in the same executable")
    args=parser.parse_args()
    evaluate(args.mode,args.start,args.count,args.batch,args.out,args.seed,args.audit_veto)
