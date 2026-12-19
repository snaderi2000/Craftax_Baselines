"""Native-only extension of the Craftax online branch-search trainer.

One single-device arm per process. The caller holds the project's device lock.
The first 8 parallel environments are excluded from world-model training:
0..3 give ongoing progress probes, 4..7 are archived for final diagnostics.
PPO remains on-policy and uses all 256 environments.
"""
import argparse
from collections import deque
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import jax
import jax.numpy as jnp
import optax
from flax import serialization
from flax.training.train_state import TrainState
from orbax.checkpoint import PyTreeCheckpointer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ppo_rnn_og import make_train
from ppo_experiment_config import Experiment
from run_reward_shaped_architectures import inference_config
from models.clean_search import BranchTransformer, GROUP_NAMES, OBS_SIZE, CONTEXT, unpack, surprise_groups, transition_losses
from experiments.clean_replay import select_indices, action_surprise

from experiments.followup_replay import (init_learning, update_learning, learning_weights,
                                         select_fixed, select_learnable)
MODES = ('fixed','learnable')
CANDIDATES, UNIFORM, TARGETED, FITS = 256, 96, 32, 4
def rows(block, lo, hi):
    return {k:x[:,lo:hi].reshape((-1,)+x.shape[2:]) for k,x in block.items()}

def batches(blocks, rng):
    n = len(blocks[0]['done'])
    # Distinct draws within each update, with identical random draws across arms.
    idx = np.stack([rng.choice(len(blocks)*n,CANDIDATES+UNIFORM,replace=False) for _ in range(FITS)])
    result = {}
    draws=[(idx//n == b, idx[idx//n==b]%n) for b in range(len(blocks))]
    for k,v in blocks[0].items():
        arr = np.empty(idx.shape + v.shape[1:],dtype=v.dtype)
        for b,block in enumerate(blocks):
            mask, positions = draws[b]
            arr[mask] = block[k][positions]
        result[k]=arr
    return result

def make_fit(mode, net):
    def forward(params, b):
        return net.apply(params, unpack(b), selected_actions=b['action'])
    def score(params,b):
        return surprise_groups(forward(params,b),b)
    def objective(params,b):
        return transition_losses(forward(params,b),b)[0]
    def fit(model, learning, batch, probe):
        def step(m,b):
            pool = {k:v[UNIFORM:] for k,v in b.items()}
            a=pool['action']
            errors=score(m.params,pool)
            proposal=select_indices('raw',a,errors,TARGETED)
            if mode=='fixed':
                choice = select_fixed(a, errors, TARGETED)
            elif mode=='learnable':
                choice = select_learnable(learning, a, errors, TARGETED)
            else:
                raise ValueError(mode)
            idx = jnp.concatenate((jnp.arange(UNIFORM),UNIFORM+choice))
            sub = {k:v[idx] for k,v in b.items()}
            loss,grad=jax.value_and_grad(objective)(m.params,sub)
            difference = (~(choice[:,None]==proposal[None,:]).any(-1)).sum()
            return m.apply_gradients(grads=grad), (loss,a,a[choice],errors,difference)
        before=score(model.params,probe)
        model,(loss,cand,picked,errors,changes) = jax.lax.scan(step,model,batch)
        after=score(model.params,probe)
        count,means=action_surprise(cand.reshape(-1),errors.reshape(-1,len(GROUP_NAMES)))
        stats=dict(loss=loss.mean(),cand=count,chosen=jnp.bincount(picked.reshape(-1),length=17),
            group_total=means*count[:,None],changed=changes.sum(),probe_before=before.mean(0),probe_after=after.mean(0))
        if mode=='learnable':
            # Only subsequent batches see this update. The probe is never replayed.
            learning=update_learning(learning, probe['action'], before, after)
            w=learning_weights(learning)
            stats.update(weight_min=w.min(),weight_max=w.max(),weight_std=w.std())
        else:
            # If a category is undersupplied, backfill the 32 targeted slots from the other.
            moves=((cand>=1) & (cand<=4)).sum(axis=-1)
            quota=jnp.maximum(jnp.minimum(moves,TARGETED//4), TARGETED-(CANDIDATES-moves))
            actual=((picked>=1) & (picked<=4)).sum(axis=-1)
            stats.update(backfills=jnp.abs(quota-TARGETED//4).sum(),
                         quota_errors=(actual!=quota).sum())
        return model,learning,stats
    return jax.jit(fit)

def run(args):
    recipe = Experiment.load(args.preset)
    recipe = replace(recipe, seed=args.seed, evaluation=replace(recipe.evaluation,seed=args.eval_seed))
    recipe.validate()
    cfg = inference_config(recipe.metadata(recipe.architectures[0],ROOT,sys.executable))
    fixed=dict(ENV_NAME='Craftax-Classic-Symbolic-v1',SYMBOLIC_ENCODER='mlp', GRU_CONCAT_OBSERVATION=True,
               LAYER_SIZE=256,NUM_ENVS=256,NUM_STEPS=64,DEATH_PENALTY=2.,LAVA_PENALTY=0.,
               MOTION_INPUTS=False,DIAMOND_REWARD=1.,PLANT_REWARD=1.,MAP_COVERAGE_BONUS=0.,
               ALL22_TERMINAL_BONUS=None,WORLD_VIEW=None,VERIFIED_PLANNER=False,SRU_GRU=False,
               ACTION_EFFECT_MODE='control',MECHANICS_GUIDANCE='none',MAP_SURVIVAL_FEATURES='none',
               NEURAL_MAP_CHANNELS=0,DATA_PARALLEL_DEVICES=1,USE_OPTIMISTIC_RESETS=False,TOTAL_TIMESTEPS=199999488)
    for k,v in fixed.items():
        if cfg.get(k)!=v:raise ValueError((k,cfg.get(k),v))
    if len(jax.devices())!=1 or jax.default_backend()!='gpu':raise RuntimeError('Need a single reserved GPU')
    cfg.update(BRANCH_MODEL=None,BRANCH_SEARCH='transformer',ONLINE_BRANCH_REPLAY=True,
               DEBUG=False,SAVE_POLICY=False,USE_WANDB=False)
    if args.updates==12207 and (args.seed not in (171,172,173) or args.eval_seed!=2026121201+args.seed-171 or args.episodes!=1024):
        raise ValueError('Unmatched final protocol')
    if not 2<=args.updates<=cfg['TOTAL_TIMESTEPS']//recipe.batch_steps:raise ValueError('bad budget')
    if args.episodes<1:raise ValueError('need a frozen evaluation')
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    def save(name,record):
        (out/name).write_text(json.dumps(record,indent=2,allow_nan=False))
    save('recipe.json',dict(config=cfg,mode=args.mode,world_reset='on_demand',updates=args.updates,episodes=args.episodes,
        training_seed=args.seed,evaluation_seed=args.eval_seed,world_seed=args.seed*100+1,groups=GROUP_NAMES,probe_lanes=[0,1,2,3],
        test_lanes=[4,5,6,7],movement_quota=8 if args.mode=='fixed' else None,gpu=os.getenv('CUDA_VISIBLE_DEVICES')))
    net=BranchTransformer()
    p=net.init(jax.random.PRNGKey(args.seed*100+1),jnp.zeros((1,CONTEXT,OBS_SIZE)))
    model=TrainState.create(apply_fn=net.apply,params=p,tx=optax.adamw(.0003))
    fit=make_fit(args.mode,net)
    learning=init_learning() if args.mode=='learnable' else None
    train = make_train(cfg, on_demand_resets=True)
    key = jax.random.split(jax.random.PRNGKey(args.seed),1)[0]
    advance=jax.jit(lambda r,w:train(key,(r,w)))
    start=time.monotonic()
    print('Initializing',args.mode, jax.devices(), 'target updates', args.updates)
    runner=jax.jit(train)(key)
    if runner[2].shape!=(256,1345):raise ValueError(runner[2].shape)
    print('Native inputs confirmed. Compiling PPO and world model.')
    rng=np.random.default_rng(args.seed*100+1)
    replay=deque(maxlen=8)
    panel=[]
    panel_steps=set(np.linspace(1,args.updates,min(64,args.updates),dtype=int))
    milestones={2,args.updates}|{(m+recipe.batch_steps-1)//recipe.batch_steps for m in recipe.checkpoint_milestones}
    with (out/'history.jsonl').open('x') as f:
        for u in range(1,args.updates+1):
            runner,metrics,factual=advance(runner,model.params)
            factual=jax.device_get(factual)
            if 'delta' in factual or factual['root_player'].shape[-1]!=22:raise ValueError('Unexpected hint')
            replay.append(rows(factual,8,None))
            if u in panel_steps:panel.append(rows(factual,4,8))
            batch=batches(replay,rng)
            probe=rows(factual,0,4)
            model,learning,stats=fit(model,learning,batch,probe)
            stats={k:v.tolist() for k,v in jax.device_get(stats).items()}
            steps=u*recipe.batch_steps
            stats.update(steps=steps,elapsed=time.monotonic()-start,ratio_error=float(metrics['training/planner_ratio_error']))
            completed=int(factual['done'].sum())
            stats.update(n_ended=completed,active=float(metrics['training/planner_active_fraction']),
                mean_return=float(metrics['returned_episode_returns']) if completed else None,
                mean_length=float(metrics['returned_episode_lengths']) if completed else None)
            if stats.get('quota_errors',0)>0:raise RuntimeError('Incorrect movement quota')
            if stats['ratio_error']>1e-3:raise RuntimeError(stats['ratio_error'])
            f.write(json.dumps(stats,allow_nan=False)+'\n')
            f.flush()
            if u<=3 or u%10==0 or u==args.updates:
                print(u,steps,'loss',round(stats['loss'],5),'elapsed',round(stats['elapsed'],2))
            if u in milestones:
                ckpt=out/'policies'/str(steps)
                ckpt.parent.mkdir(exist_ok=True)
                cp=PyTreeCheckpointer()
                try:
                    cp.save(str(ckpt),jax.device_get(runner[0]))
                finally:
                    if hasattr(cp,'close'):cp.close()
                world=out/f'world-{steps}.msgpack'
                world.write_bytes(serialization.msgpack_serialize(dict(version=2,params=jax.device_get(model.params))))
                if learning is not None:
                    (out/f'learning-{steps}.msgpack').write_bytes(serialization.to_bytes(jax.device_get(learning)))
                if u==2:
                    from evaluate_reward_shaped_ppo import load_frozen_params
                    actual = load_frozen_params(ckpt)
                    for a,b in zip(jax.tree_util.tree_leaves(actual),jax.tree_util.tree_leaves(runner[0].params)):
                        np.testing.assert_allclose(a,b,rtol=0,atol=0)
                    print("Confirmed PPO roundtrip")
                conf=f'inference-{steps}.json'
                save(conf,dict(cfg,BRANCH_MODEL=str(world),ONLINE_BRANCH_REPLAY=False))
    np.savez(out/'panel.npz',**{k:np.concatenate([b[k] for b in panel]) for k in panel[0]})
    print('Frozen evaluation',steps)
    os.execv(sys.executable,[sys.executable,'-u',str(ROOT/'evaluate_reward_shaped_ppo.py'),
             '--checkpoint',str(ckpt),'--config-json',str(out/conf),'--out',str(out/'final_eval'),
             '--episodes',str(args.episodes),'--batch',str(min(32,args.episodes)),
             '--seed',str(args.eval_seed),'--temperature','1'])

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preset',type=Path,default=ROOT/'experiments/ppo_presets/native_followups_200m.json')
    ap.add_argument('--mode',choices=MODES,required=True)
    ap.add_argument('--seed',type=int,default=171)
    ap.add_argument('--eval-seed',type=int,default=2026121201)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--updates',type=int,default=2)
    ap.add_argument('--episodes',type=int,default=2)
    run(ap.parse_args())
