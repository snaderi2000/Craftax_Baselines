"""Replay evaluation failures and attribute the terminal health change by simulator stage."""
import argparse,csv,json
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic import game_logic as g
from craftax.craftax_classic.constants import Achievement,Action
from orbax.checkpoint import PyTreeCheckpointer
from cap_reward_shaped_runs import try_evaluation_lock
from evaluate_reward_shaped_ppo import select_policy_actions
from ppo_rnn_og import ActorCriticRNN,initialize_recurrent_carry
from symbolic_motion_inputs import with_motion_inputs
from symbolic_map_memory import simulator_state

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--evaluation',type=Path,required=True)
parser.add_argument('--config',type=Path,required=True)
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--gpu',type=int,required=True)
args=parser.parse_args()
out=args.out
out.mkdir(exist_ok=True,parents=True)
lock=try_evaluation_lock(args.gpu)
while lock is None:
    import time
    time.sleep(10)
    lock=try_evaluation_lock(args.gpu)
cfg=json.loads(args.config.read_text())
summary=json.loads((args.evaluation/'summary.json').read_text())
assert summary['world_seeds_file'] is None and summary['temperature']==1.0
seed=summary['evaluation_seed']
rawenv=make_craftax_env_from_name(cfg['ENV_NAME'],auto_reset=False)
env=with_motion_inputs(rawenv,cfg)
p=env.default_params
static=rawenv.static_env_params
policy=ActorCriticRNN(17,cfg)
checkpoint=Path(summary['checkpoint'])
weights=PyTreeCheckpointer().restore(str(checkpoint/'default'))['params']
rows=list(csv.DictReader((args.evaluation/'episodes.csv').open()))
rows=sorted((r for r in rows if int(r['length'])<600 and (r['nonlava_death']=='True' or r['lava']=='True')),key=lambda r:int(r['length']))
batch=64

def diagnostic(s,key,action):
    effective=jnp.where(s.is_sleeping,Action.NOOP.value,action)
    k,sub=jax.random.split(key)
    before=g.do_action(sub,g.do_crafting(s,effective),effective,static)
    before=g.move_player(g.place_block(before,effective,static),effective)
    _,sub=jax.random.split(k)
    mobs=g.update_mobs(sub,before,p,static)
    z=(mobs.zombies.attack_cooldown==5).sum()
    zd=2*z+5*((z>0)&before.is_sleeping)
    cd=before.player_health-mobs.player_health
    final=g.update_player_intrinsics(mobs,effective)
    return jnp.array([before.player_health,zd,cd-zd,mobs.player_health-final.player_health,
                      final.player_food,final.player_drink,final.player_energy,final.is_sleeping,before.is_sleeping])

@jax.jit
def replay(ids):
    keys=jax.vmap(lambda i:jax.random.split(jax.random.fold_in(jax.random.PRNGKey(seed),i),2))(ids)
    obs,states=jax.vmap(env.reset,in_axes=(0,None))(keys[:,0],p)
    raw=simulator_state(states)
    init=(0,obs,states,keys[:,1],jnp.zeros(batch,bool),initialize_recurrent_carry(batch,cfg),
          jnp.zeros(batch,jnp.int32),jnp.zeros(batch),raw,keys[:,1],jnp.zeros(batch,jnp.int32),
          raw.achievements)
    def step(c):
        t,obs,states,keys,done,h,length,ret,last,key,act,ach=c
        sk=jax.vmap(lambda k:jax.random.split(k,3))(keys)
        h,pi,_=policy.apply(weights,h,(obs[None],done[None]))
        a=select_policy_actions(pi.logits[0],sk[:,1])
        obs,ns,r,end,_=jax.vmap(env.step,in_axes=(0,0,0,None))(sk[:,2],states,a,p)
        died=end&~done
        def select(new,old):
            return jnp.where(died.reshape((batch,)+(1,)*(new.ndim-1)),new,old)
        last=jax.tree_util.tree_map(select,simulator_state(states),last)
        return (t+1,obs,ns,sk[:,0],done|end,h,length+(~done),ret+r*(~done),last,
                select(sk[:,2],key),select(a,act),select(simulator_state(ns).achievements,ach))
    c=jax.lax.while_loop(lambda c:(c[0]<10000)&~c[4].all(),step,init)
    return c[6],c[7],c[11],jax.vmap(diagnostic)(c[8],c[9],c[10])

fields=['hp_before','zombie_damage','arrow_damage','deprivation_damage','food','water','energy','sleeping_after','sleeping_before']
results=[]
for start in range(0,len(rows),batch):
    chunk=rows[start:start+batch]
    ids=[int(r['episode']) for r in chunk]
    n,ret,ach,diag=jax.device_get(replay(jnp.array(ids+[ids[-1]]*(batch-len(ids)))))
    for i,r in enumerate(chunk):
        expected=[int(r[a.name.lower()]) for a in Achievement]
        match=(int(n[i])==int(r['length']) and np.array_equal(ach[i],expected)
               and abs(float(ret[i])-float(r['original_return']))<1e-4)
        results.append(dict(episode=ids[i],recorded_length=r['length'],replayed_length=int(n[i]),matched=match,lava=r['lava']=='True',
                            **dict(zip(fields,map(int,diag[i])))))
    with (out/'terminal_steps.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=results[0]);w.writeheader();w.writerows(results)
    print(len(results),'of',len(rows),'verified',sum(r['matched'] for r in results),flush=True)

from collections import Counter
causes=Counter()
for row in results:
    if not row['matched']:
        causes['unverified']+=1
        continue
    combat=row['zombie_damage']+row['arrow_damage']>0
    depletion=row['deprivation_damage']>0
    cause=('lava' if row['lava'] else 'mixed' if combat and depletion else
           'combat' if combat else 'depletion' if depletion else 'other')
    causes[cause]+=1
(out/'summary.json').write_text(json.dumps(dict(early_deaths=len(rows),causes=causes),indent=2))
