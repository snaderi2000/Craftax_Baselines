"""Collect ordinary states and pre-death states on fresh training worlds with SRU history."""
import argparse
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization
from orbax.checkpoint import PyTreeCheckpointer
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import BlockType
from evaluate_reward_shaped_ppo import select_policy_actions
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from symbolic_motion_inputs import with_motion_inputs
from symbolic_map_memory import simulator_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    root = args.out
    root.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(args.config.read_text())
    net = ActorCriticRNN(17, cfg)
    weights = PyTreeCheckpointer().restore(str(args.checkpoint.resolve()/'default'))['params']
    env = with_motion_inputs(make_craftax_env_from_name(cfg['ENV_NAME'], False), cfg)
    batch, worlds, seed = 128, 512, 793462
    generator = np.random.default_rng(seed)
    tree = jax.tree_util.tree_map

    @jax.jit
    def collect(ids, times, offsets):
        keys = jax.vmap(lambda i: jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed), i), 2))(ids)
        obs, state = jax.vmap(env.reset, in_axes=(0,None))(keys[:,0], env.default_params)
        hidden = initialize_recurrent_carry(batch,cfg)
        template = (obs,state,hidden)
        saved = tree(lambda x:jnp.zeros((5,*x.shape),x.dtype),template)
        def step(c):
            t,obs,state,hidden,keys,done,length,death,saved = c
            sk = jax.vmap(lambda k:jax.random.split(k,3))(keys)
            current = (obs,state,hidden)
            flags = jnp.concatenate((times==t, ((t<600)&(t%20==offsets))[None]), axis=0)&~done
            def record(old, new):
                mask = flags.reshape((*flags.shape,)+(1,)*(new.ndim-1))
                return jnp.where(mask,new[None],old)
            saved = tree(record,saved,current)
            hidden,pi,_ = net.apply(weights,hidden,(obs[None],done[None]))
            action = select_policy_actions(pi.logits[0],sk[:,1])
            obs,state,_,end,_ = jax.vmap(env.step,in_axes=(0,0,0,None))(sk[:,2],state,action,env.default_params)
            raw = simulator_state(state)
            lethal=(raw.player_health<=0)|(raw.map[jnp.arange(batch),raw.player_position[:,0],raw.player_position[:,1]]==BlockType.LAVA.value)
            return (t+1,obs,state,hidden,sk[:,0],done|end,length+(~done),death|(~done&end&lethal),saved)
        initial=(0,obs,state,hidden,keys[:,1],jnp.zeros(batch,bool),jnp.zeros(batch,jnp.int32),jnp.zeros(batch,bool),saved)
        out=jax.lax.while_loop(lambda c:(c[0]<10000)&~c[5].all(),step,initial)
        return out[6],out[7],out[8]

    chunks, labels, provenance = [], [], []
    for first in range(0, worlds, batch):
        times=np.array([generator.choice(10000,4,replace=False) for _ in range(batch)],dtype=np.int32).T
        offsets=generator.integers(0,20,batch,dtype=np.int32)
        lengths,deaths,saved=jax.device_get(collect(jnp.arange(first,first+batch),times,offsets))
        early=deaths&(lengths<600)
        tail=lengths-1-(lengths-1-offsets)%20
        times=np.vstack((times,tail))
        keep=(times>=0)&(times<lengths)
        keep[-1]&=early&~(times[:-1]==tail).any(axis=0)
        near=early&(times>=lengths-20)&keep
        chunks.append(tree(lambda x:x[keep],saved))
        labels.extend(near[keep])
        for slot,lane in zip(*np.where(keep)):
            provenance.append((first+lane,times[slot,lane],lengths[lane],bool(deaths[lane]),bool(near[slot,lane])))
        print('Collected',first+batch,'worlds;',len(labels),'states;',sum(labels),'near death',flush=True)
    assert 0<sum(labels)<len(labels)
    obs,state,h=tree(lambda *xs:np.concatenate(xs),*chunks)
    temp=root/'bank.tmp'
    temp.write_bytes(serialization.to_bytes((obs,state,h,np.array(labels,bool))))
    temp.replace(root/'bank.msgpack')
    with (root/'slots.csv').open('w') as f:
        w=csv.writer(f);w.writerow(('training_episode','snapshot_step','episode_length','died','near'));w.writerows(provenance)
    (root/'bank.json').write_text(json.dumps(dict(seed=seed,worlds=worlds,checkpoint=str(args.checkpoint.resolve()),states=len(labels),near=int(sum(labels))),indent=2))

if __name__=='__main__':
    main()
