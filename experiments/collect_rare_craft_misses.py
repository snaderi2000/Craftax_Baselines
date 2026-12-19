"""Probe failed iron crafts in naturally visited states missing one prerequisite."""
import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from evaluate_reward_shaped_ppo import load_frozen_params, select_policy_actions
from models.all_action_search import PlanningHistory, grid_codes, oracle_branches
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from symbolic_motion_inputs import with_motion_inputs
from wrappers import ClassicDeathPenaltyWrapper


def collect(args):
    cfg=json.loads((args.policy/'inference_config.json').read_text())
    checkpoint=Path(json.loads((args.policy/'progress.json').read_text())['final_checkpoint'])
    params=load_frozen_params(checkpoint)
    policy=ActorCriticRNN(17,cfg)
    base=with_motion_inputs(ClassicDeathPenaltyWrapper(
        make_craftax_env_from_name(cfg['ENV_NAME'],auto_reset=False),cfg['DEATH_PENALTY']),cfg)
    env=PlanningHistory(base)
    batch=64
    @jax.jit
    def worlds(ids):
        keys=jax.vmap(jax.random.PRNGKey)(ids)
        split=jax.vmap(lambda k:jax.random.split(k,4))
        keys=split(keys)
        obs,state=jax.vmap(env.reset,in_axes=(0,None))(keys[:,0],env.default_params)
        def step(c,_):
            obs,state,hidden,keys,dead,count,selected=c
            keys=split(keys)
            tiles=obs[:,:1323].reshape(batch,63,21)[:,:,[11,12]]
            nearby=tiles[:,jnp.array([21,22,23,30,32,39,40,41]),:].any(1)
            inventory=obs[:,1323:1345]
            needed=(inventory[:,:4]>.05).sum(1)+nearby.sum(1)
            eligible=(~dead)&(needed==5)&(inventory[:,8]<.05)&(inventory[:,11]<.05)&(inventory[:,21]<.5)
            count=count+eligible
            take=eligible & (jax.vmap(jax.random.uniform)(keys[:,3]) < 1/jnp.maximum(count,1))
            def choose(new,old):
                return jnp.where(take.reshape((batch,)+(1,)*(old.ndim-1)),new,old)
            selected=jax.tree.map(choose,state,selected)
            hidden,pi,_=policy.apply(params,hidden,(obs[None],dead[None]))
            actions=select_policy_actions(pi.logits[0],keys[:,1])
            nxt,ns,_,done,_=jax.vmap(env.step,in_axes=(0,0,0,None))(keys[:,2],state,actions,env.default_params)
            return (nxt,ns,hidden,keys[:,0],dead|done,count,selected),None
        start=(obs,state,initialize_recurrent_carry(batch,cfg),keys[:,1],jnp.zeros(batch,bool),
               jnp.zeros(batch,jnp.int32),state)
        final,_=jax.lax.scan(step,start,None,length=1536)
        selected=final[-1]
        obs,r,d=oracle_branches(base,selected.env_state,final[3])
        actions=jnp.array([13,16])
        obs=obs[:,actions]
        t,m=grid_codes(obs)
        rt,rm=grid_codes(selected.history)
        return final[-2],dict(root_terrain=rt.astype(jnp.uint8),root_mob=rm.astype(jnp.uint8),
                root_player=selected.history[...,1323:],terrain=t.astype(jnp.uint8),mob=m.astype(jnp.uint8),
                player=obs[...,1323:1345],delta=obs[...,-2:],reward=r[:,actions],done=d[:,actions])
    groups=[]
    for first in range(795000,796024,batch):
        ids=np.arange(first,first+batch,dtype=np.uint32)
        n,labels=jax.device_get(worlds(ids))
        keep=n>0
        groups.append(dict(seed=ids[keep],**{k:v[keep] for k,v in labels.items()}))
        print(first,int(keep.sum()),flush=True)
    data={k:np.concatenate([g[k] for g in groups]) for k in groups[0]}
    assert np.all(data['player'][:,0,8]<.05) and np.all(data['player'][:,1,11]<.05)
    assert np.all(data['reward']<.5)
    with args.out.open('xb') as f:np.savez_compressed(f,**data)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    collect(p.parse_args())
