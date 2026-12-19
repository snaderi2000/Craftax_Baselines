"""Paired environment-only benchmark. Run from an isolated study code snapshot."""
import argparse, json, statistics, time
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name
from wrappers import AutoResetEnvWrapper, BatchEnvWrapper, ClassicDeathPenaltyWrapper, LogWrapper
from models.clean_search import FactualHistory
from on_demand_resets import OnDemandResetBatch

def identical(a,b,label):
    left,sa=jax.tree_util.tree_flatten(jax.device_get(a))
    right,sb=jax.tree_util.tree_flatten(jax.device_get(b))
    if sa!=sb:raise AssertionError('Structures differ')
    for i,(x,y) in enumerate(zip(left,right)):
        if x.shape!=y.shape or x.dtype!=y.dtype or x.tobytes()!=y.tobytes():
            raise AssertionError((label,i,x.shape,y.shape,x.dtype,y.dtype,np.sum(x!=y)))
    return len(left)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--samples',type=int,default=12)
    ap.add_argument('--n',type=int,default=256)
    ap.add_argument('--capacity',type=int,default=8)
    args=ap.parse_args()
    n=args.n
    c=args.capacity
    raw=make_craftax_env_from_name('Craftax-Classic-Symbolic-v1',False)
    params=raw.default_params
    env=LogWrapper(FactualHistory(ClassicDeathPenaltyWrapper(raw,2.)))
    base=BatchEnvWrapper(AutoResetEnvWrapper(env),n)
    alt=OnDemandResetBatch(env,n)
    k0,k1,ka=jax.random.split(jax.random.PRNGKey(8842),3)
    acts=jax.random.randint(ka,(n,),0,17)
    start=time.monotonic()
    a=base.reset(k0,params)
    identical(a,alt.reset(k0,params),'initial reset')
    _,st=a
    st=jax.tree_util.tree_map(lambda x:jax.lax.convert_element_type(x,x.dtype),st)
    print('Initial reset matched',jax.devices(),flush=True)
    def force(num,death=False):
        # Use nonconsecutive lanes, including high lane IDs. Preserve the base step.
        mask=jnp.asarray(np.random.default_rng(27).permutation(n)<num)
        episode=st.env_state.env_state
        if death:
            episode=episode.replace(player_health=jnp.where(mask,0,episode.player_health))
        else:
            episode=episode.replace(timestep=jnp.where(mask,params.max_timesteps-1,episode.timestep))
        return st.replace(env_state=st.env_state.replace(env_state=episode))
    def call(e,key,s):
        return jax.block_until_ready(e.step(key,s,acts,params))
    cases=[]
    for count,death in [(0,False),(1,False),(3,True),(c,False),(c+1,False),(n,False)]:
        st0=force(count,death)
        k=jax.random.fold_in(k1,count)
        out=call(base,k,st0)
        other=call(alt,k,st0)
        leaves=identical(out,other,(count,death))
        actual=int(np.sum(np.asarray(out[3])))
        if actual!=count:raise AssertionError((count,actual))
        cases.append(dict(requested=count,forced_health=death,actual=actual,matching_leaves=leaves))
        print('match',cases[-1],flush=True)
    # Validate chained updates from real mixed reset output.
    s1=s2=force(4)
    for t in range(10):
        k=jax.random.fold_in(ka,t)
        left=call(base,k,s1);right=call(alt,k,s2)
        identical(left,right,('trajectory',t))
        s1=left[1];s2=right[1]
    print('Chained steps matched',flush=True)
    preflight=time.monotonic()-start
    stats=[]
    for count in (0,1,c,c+1):
        state=force(count)
        timings={'original':[],'candidate':[]}
        for i in range(args.samples+2):
            k=jax.block_until_ready(jax.random.fold_in(k0,127+i))
            order=[('original',base),('candidate',alt)]
            for name,e in order[::(-1 if i%2 else 1)]:
                then=time.perf_counter()
                value=call(e,k,state)
                elapsed=1000*(time.perf_counter()-then)
                if i>=2:timings[name].append(elapsed)
        medians={k:statistics.median(v) for k,v in timings.items()}
        print(count,medians,flush=True)
        stats.append(dict(done=count,median_ms=medians,samples_ms=timings))
    report=dict(device=str(jax.devices()),jax=jax.__version__,num_envs=n,algorithm="one-world-per-completed-lane",
                chained_steps=10,validation=cases,preflight_seconds=preflight,timings=stats)
    with args.out.open('x') as f:json.dump(report,f,indent=2)
if __name__=='__main__':main()
