"""Shape check at production dimensions, then a tiny real native PPO update on CPU."""
import json
from pathlib import Path
from unittest.mock import patch
import jax
import jax.numpy as jnp
import numpy as np
from models.clean_search import BranchTransformer, OBS_SIZE, CONTEXT, FactualHistory
from ppo_rnn_og import make_train

def check():
    recipe=json.loads(Path(__file__).with_name('reset_recipe.json').read_text())
    cfg=recipe['config']
    key=jax.random.split(jax.random.PRNGKey(170),1)[0]
    model=BranchTransformer()
    pp=model.init(jax.random.PRNGKey(17001),jnp.zeros((1,CONTEXT,OBS_SIZE)))
    train=make_train(dict(cfg),on_demand_resets=True)
    runner=jax.eval_shape(train,key)
    advanced,metrics,factual=jax.eval_shape(lambda r,p: train(key,(r,p)),runner,pp)
    assert runner[2].shape==advanced[2].shape==(256,1345)
    assert factual['action'].shape==(64,256)
    print('Full native trace OK',advanced[2].shape,factual['action'].shape,flush=True)
    if '--trace-only' in __import__('sys').argv:return

    calls=[]
    original=FactualHistory.reset
    def tap(k):
        calls.extend(map(tuple,np.asarray(k).reshape(-1,2).tolist()))
    def counted(self,k,params):
        jax.debug.callback(tap,k)
        return original(self,k,params)
    small=dict(cfg,NUM_ENVS=8,NUM_STEPS=2,NUM_MINIBATCHES=2,UPDATE_EPOCHS=1)
    with patch.object(FactualHistory,'reset',counted):
        sim=make_train(small,on_demand_resets=True)
        r=jax.block_until_ready(jax.jit(sim)(key))
        jax.effects_barrier()
        assert len(calls)==8,len(calls)
        print('Initial worlds',len(calls),flush=True)
        state=r[1]
        episode=state.env_state.env_state
        episode=episode.replace(timestep=episode.timestep.at[jnp.array([1,7])].set(9999))
        state=state.replace(env_state=state.env_state.replace(env_state=episode))
        r=(r[0],state,*r[2:])
        advance=jax.jit(lambda r,w:sim(key,(r,w)))
        total=8
        for i in range(2):
            r,m,data=jax.block_until_ready(advance(r,pp))
            jax.effects_barrier()
            done=int(data['done'].sum())
            total+=done
            if i==0:assert bool(data['done'][0,1]) and bool(data['done'][0,7])
            assert total==len(calls)==len(set(calls)),(total,len(calls))
            assert int(r[0].step)==(i+1)*2
            assert float(m['training/planner_ratio_error'])<1.e-3
            print('PPO update',i+1,'done',done,'total actual world calls',total,flush=True)
    print('PPO RESET CHECK PASSED',flush=True)
if __name__=='__main__':check()
