"""Fit an optional navigation residual on the existing board policy and score matched live pins."""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from flax import serialization
import optax
import orbax.checkpoint as ocp

from evaluate_reward_shaped_ppo import build_evaluator, jax, jnp, make_craftax_env_from_name
from craftax.craftax_classic.constants import BlockType
from craftax.craftax_classic.renderer import render_craftax_symbolic
from experiments import supervised_pin_navigation as old
from fixed_world_seeds import read_world_seeds
from models.actor_critic_map_mlp import map_mlp_network
from models.pinned_board import PinnedBoardPolicy, waypoint_features
from symbolic_map_memory import with_map_memory

BATCH = 64
SOURCE = ROOT/'concept_mapping/runs/frozen_v1_attention_fast_continue100m/map_mlp'
TEST = old.OUT/'episodes.csv'
SEED = 912028


def make_bank(worlds, test_rows, warmup, encode, rng):
    states, observations, seeds, pins, indices, labels = [], [], [], [], [], []
    for start in range(0, len(worlds), BATCH):
        batch = worlds[start:start+BATCH]
        _, state, dead = warmup(np.resize(batch, BATCH))
        obs, state = encode(state)
        maps, pos, dead = jax.device_get((state.terrain, state.position, dead))
        keep = []
        for lane, seed in enumerate(batch):
            if dead[lane]:
                if test_rows: raise AssertionError('Historical evaluation start died')
                continue
            targets, correct, distance, direct, away = old.routes(maps[lane], pos[lane])
            if test_rows:
                row = test_rows[int(seed)]
                assert tuple(pos[lane]) == (int(row['start_row']), int(row['start_col']))
                pin = [int(row['pin_row']),int(row['pin_col'])]
                choices = np.flatnonzero((targets == pin).all(1))
                assert len(choices)==1 and distance[choices[0]] == int(row['shortest_route'])
            else:
                choices = []
                for subset in (distance <= 6, (distance > 6) & (distance == direct),
                               (distance > direct) & ~away, away):
                    ix = np.flatnonzero(subset)
                    if len(ix): choices.extend(rng.choice(ix, min(24,len(ix)), replace=False))
            if not len(choices): continue
            idx = len(seeds)
            seeds.append(int(seed))
            keep.append(lane)
            pins.extend(targets[choices])
            labels.extend(correct[choices])
            indices.extend([idx]*len(choices))
        if keep:
            states.append(jax.tree_util.tree_map(lambda x: x[np.array(keep)], state))
            observations.append(obs[np.array(keep)])
    return (jax.tree_util.tree_map(lambda *xs:jnp.concatenate(xs), *states), jnp.concatenate(observations),
            np.array(seeds), np.array(indices), np.array(pins), np.array(labels))


def make_rollout(env, policy, base):
    step = jax.vmap(env.step,in_axes=(0,0,0,None))
    @jax.jit
    def rollout(params, obs, state, pins, action_keys, dynamics_keys):
        supplied = (pins >= 0).all(-1)
        def one(carry,t):
            obs, state, active = carry
            inputs = policy.prepare(base,obs,pins)
            pi, value = policy.read(params,*inputs)
            actions = jax.vmap(jax.random.categorical)(old.tick_keys(action_keys,t),pi.logits)
            new_obs, new_state, reward, done, _ = step(old.tick_keys(dynamics_keys,t),state,actions,env.default_params)
            reached = active & supplied & ~done & (new_state.position == pins).all(-1)
            lava = new_state.terrain[jnp.arange(len(pins)),new_state.position[:,0],new_state.position[:,1]] == BlockType.LAVA.value+1
            reward = reward - 2*(done & lava) + 5*reached - .01*supplied
            ended = done | reached | (supplied & (t == old.HORIZON-1))
            record = (inputs,actions,pi.log_prob(actions),value,reward,ended,active,reached,active & done)
            return (new_obs,new_state,active & ~ended), record
        (obs,_,_), data = jax.lax.scan(one,(obs,state,jnp.ones(len(pins),bool)),jnp.arange(old.HORIZON))
        _, bootstrap = policy.apply({'base':base,'waypoint':params},obs,pins)
        return data, bootstrap
    return rollout


def make_ppo_update(policy, optimizer):
    @jax.jit
    def update(params, opt_state, data, bootstrap, rng):
        inputs, actions, logp, values, rewards, ends, active, _, _ = data
        def gae(carry,row):
            advantage, next_value = carry
            v,r,done = row
            delta = r + .99*(1-done)*next_value-v
            adv = delta + .99*.95*(1-done)*advantage
            return (adv,v),adv
        _,adv = jax.lax.scan(gae,(jnp.zeros_like(bootstrap),bootstrap),(values,rewards,ends),reverse=True)
        target=adv+values
        # Ordinary mode is frozen by construction. It has no trainable terms.
        mask=active & inputs[-1]
        mean=(adv*mask).sum()/jnp.maximum(mask.sum(),1)
        scale=jnp.sqrt(((adv-mean)**2*mask).sum()/jnp.maximum(mask.sum(),1)+1e-8)
        dataset=jax.tree_util.tree_map(lambda x:x.reshape((-1,)+x.shape[2:]),
            (inputs,actions,logp,values,(adv-mean)/scale,target,mask))
        def optimize(carry, indices):
            params, opt_state=carry
            xs,act,old_lp,old_value,a,ret,valid=jax.tree_util.tree_map(lambda x:x[indices],dataset)
            def loss(params):
                pi,v=policy.read(params,*xs)
                ratio=jnp.exp(pi.log_prob(act)-old_lp)
                actor=-jnp.minimum(ratio*a,jnp.clip(ratio,.8,1.2)*a)
                clipped=old_value+jnp.clip(v-old_value,-.2,.2)
                critic=.25*jnp.maximum((v-ret)**2,(clipped-ret)**2)
                return ((actor+critic-.01*pi.entropy())*valid).sum()/jnp.maximum(1,valid.sum())
            updates,opt_state=optimizer.update(jax.grad(loss)(params),opt_state,params)
            return (optax.apply_updates(params,updates),opt_state),None
        permutations=jax.vmap(lambda k:jax.random.permutation(k,actions.size))(jax.random.split(rng,4))
        return jax.lax.scan(optimize,(params,opt_state),permutations.reshape(-1,256))[0]
    return update


def evaluate_pins(out,label,bank,policy_params,rollout,rows):
    states,obs,seeds,indices,pins,_=bank
    records=[]
    for offset in range(0,len(seeds),BATCH):
        ix=np.arange(offset,min(offset+BATCH,len(seeds)))
        ixp=np.resize(ix,BATCH)
        s=seeds[ixp].astype(np.uint32)
        data,_=rollout(policy_params,obs[ixp],jax.tree_util.tree_map(lambda x:x[ixp],states),
                       pins[ixp],old.keys(s,501),old.keys(s,502))
        active,hit,died=jax.device_get(data[-3:])
        for lane,index in enumerate(ix):
            source=rows[int(seeds[index])]
            dist=int(source['shortest_route'])
            n=int(active[:,lane].sum())
            success=int(hit[:,lane].any())
            records.append(dict(seed=int(seeds[index]),pin_row=pins[index,0],pin_col=pins[index,1],
                shortest_route=dist,steps=n,reached=success,died=int(died[:,lane].any()),
                efficiency=success*dist/max(n,dist)))
    with (out/(label+'.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
    return dict(worlds=len(records),reached=sum(r['reached'] for r in records),died=sum(r['died'] for r in records),
                efficiency=float(np.mean([r['efficiency'] for r in records])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--updates',type=int,default=160)
    p.add_argument('--train-worlds',type=int,default=768)
    args=p.parse_args()
    out=args.out;out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(SEED)
    cfg=json.loads((SOURCE/'inference_config.json').read_text())
    (out/'inference_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    ckpt=Path(json.loads((SOURCE/'progress.json').read_text())['final_checkpoint'])
    base=ocp.PyTreeCheckpointer().restore(str(ckpt/'default'))['params']
    policy=PinnedBoardPolicy(map_mlp_network(cfg))
    sim=make_craftax_env_from_name(cfg['ENV_NAME'],False)
    env=with_map_memory(sim,cfg)
    v5_cfg,_,v5_params=old.model()
    warmup=old.pin_start_generator(with_map_memory(sim,v5_cfg),map_mlp_network(v5_cfg),v5_params)
    encode=jax.jit(jax.vmap(lambda state:env.observe(render_craftax_symbolic(state.env_state),state)))
    rows={int(r['seed']):r for r in csv.DictReader(TEST.open()) if r['worker']=='map'}
    heldout=np.asarray(list(rows),np.uint32)
    normal_seeds=np.array(read_world_seeds(ROOT/'concept_mapping/runs/v6_board_only_imitation_10m/heldout_64.json'),np.uint32)
    train_worlds=rng.integers(0,2**32,args.train_worlds,dtype=np.uint32)
    assert len(np.unique(train_worlds))==len(train_worlds) and not np.intersect1d(train_worlds,np.r_[heldout,normal_seeds]).size
    test=make_bank(heldout,rows,warmup,encode,rng)
    train=make_bank(train_worlds,None,warmup,encode,rng)
    state,obs,seeds,indices,pins,labels=train
    print('Preparing navigation examples',len(seeds),len(pins),flush=True)
    # Cache the frozen parent outputs once per start for imitation training.
    def outputs(x):
        pi,v=policy.base.apply(base,x)
        return pi.logits,v
    forward=jax.jit(outputs)
    cached=[forward(obs[np.resize(np.arange(i,min(i+BATCH,len(obs))),BATCH)]) for i in range(0,len(obs),BATCH)]
    logits,values=jax.tree_util.tree_map(lambda *xs:jnp.concatenate(xs)[:len(obs)],*cached)
    idx=jnp.asarray(indices);goals=jnp.asarray(pins);answers=jnp.asarray(labels)
    def example(i):
        j=idx[i]
        return waypoint_features(obs[j],goals[i]),logits[j],values[j],jnp.ones(len(i),bool)
    inputs=example(jnp.arange(16))
    params=policy.adjustment.init(jax.random.PRNGKey(SEED),*inputs[:3])
    pi,v=policy.read(params,*inputs)
    np.testing.assert_allclose(pi.probs,jax.nn.softmax(inputs[1]),atol=1e-6)
    np.testing.assert_array_equal(v,inputs[2])
    roll=make_rollout(env,policy,base)
    result={'source':str(ckpt),'train_worlds':len(seeds),'training_labels':len(pins),'seed':SEED,
            'untrained':evaluate_pins(out,'untrained',test,params,roll,rows)}
    print('Untrained',result['untrained'],flush=True)
    optimizer=optax.adam(.001)
    @jax.jit
    def imitate(params,opt_state,i):
        def objective(weights):
            pi,_=policy.read(weights,*example(i))
            correct=answers[i]
            step_logp = (correct * jax.nn.log_softmax(pi.logits)[:, 1:5]).sum(-1) / correct.sum(-1)
            return -step_logp.mean()
        grad=jax.grad(objective)(params)
        change,opt_state=optimizer.update(grad,opt_state,params)
        return optax.apply_updates(params,change),opt_state
    opt_state=optimizer.init(params)
    for t in range(1600):
        params,opt_state=imitate(params,opt_state,rng.integers(len(pins),size=256))
    (out/'imitation.msgpack').write_bytes(serialization.to_bytes(params))
    result['imitation']=evaluate_pins(out,'imitation',test,params,roll,rows)
    print('Imitation',result['imitation'],flush=True)
    optimizer=optax.chain(optax.clip_by_global_norm(1.),optax.adam(.0003))
    update=make_ppo_update(policy,optimizer)
    opt_state=optimizer.init(params)
    transitions=0
    for t in range(args.updates):
        ix=rng.integers(len(pins),size=BATCH)
        j=indices[ix]
        targets=pins[ix].copy()
        targets[rng.random(BATCH)<.25]=-1
        ks=rng.integers(0,2**32,size=BATCH,dtype=np.uint32)
        data,bootstrap=roll(params,obs[j],jax.tree_util.tree_map(lambda x:x[j],state),targets,old.keys(ks,501),old.keys(ks,502))
        params,opt_state=update(params,opt_state,data,bootstrap,jax.random.PRNGKey(SEED+t))
        transitions+=int(data[-3].sum())
        if (t+1)%40==0: print('PPO updates',t+1,'active transitions',transitions,flush=True)
    assert all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves((params,opt_state)))
    (out/'waypoint.msgpack').write_bytes(serialization.to_bytes(params))
    full=policy.load(base,out/'waypoint.msgpack')
    result['ppo']=evaluate_pins(out,'ppo',test,full['waypoint'],roll,rows)
    result.update(ppo_updates=args.updates,ppo_slots=args.updates*BATCH*old.HORIZON,active_transitions=transitions)
    normal=build_evaluator(env,policy,full,cfg,seed=209651,batch=64,world_seeds=jnp.asarray(normal_seeds))
    normal_out=jax.device_get(normal(jnp.arange(64)))
    result['ordinary_all22']=int(np.asarray(normal_out[5]).all(axis=1).sum())
    baseline=list(csv.DictReader((SOURCE/'evaluation_wallclock/episodes.csv').open()))
    np.testing.assert_array_equal(normal_out[4],np.array([int(r['length']) for r in baseline]))
    from craftax.craftax_classic.constants import Achievement
    for achievement in Achievement:
        np.testing.assert_array_equal(normal_out[5][:,achievement.value],np.array([int(r[achievement.name.lower()]) for r in baseline]))
    result['ordinary_worlds_matching_parent']=64
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)


if __name__=='__main__':
    main()
