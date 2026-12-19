"""Native-only extension of the Craftax online branch-search trainer.

One single-device arm per process. The caller holds the project's device lock.
The first 8 parallel environments are excluded from world-model training:
0..3 give ongoing progress probes, 4..7 are archived for final diagnostics.
PPO uses all 256 environments. The two exploration arms mask external
probe choices out of the actor loss and replay their exact sampling law.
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

from experiments.action_dependent import select_dependent
from experiments.meta_replay import init_meta, select_meta, update_meta
from experiments.episodic_memory import ARMS, Practice, lanes
from experiments.event_features import EventEncoder
from experiments.stream import StreamWriter
from models.sequence_aux import init_aux, update_aux
MODES = ('uniform', 'raw', 'dependent', 'meta')
CANDIDATES, UNIFORM, TARGETED, FITS = 256, 96, 32, 4
def rows(block, lo, hi):
    return {k:x[:,lo:hi].reshape((-1,)+x.shape[2:]) for k,x in block.items()}

def batches(blocks, rng, exclude=(), end=0, width=0):
    n = len(blocks[0]['done'])
    # Distinct draws within each update, with identical random draws across arms.
    idx = np.stack([rng.choice(len(blocks)*n,CANDIDATES+UNIFORM,replace=False) for _ in range(FITS)])
    if exclude:
        if width <= 0 or n % width:
            raise ValueError('Expected whole replay timesteps')
        low = end - len(blocks) * n // width
        forbidden = [set() for _ in range(FITS)]
        for fit, tick, lane in exclude:
            if not (0 <= fit < FITS and 0 <= lane < width and tick < end):
                raise ValueError('Invalid reserved replay coordinate')
            if tick >= low:
                forbidden[fit].add((tick - low) * width + lane)
        # Redraw only collisions, on a separate RNG stream so later paired
        # draws remain aligned even when different methods reserve different rows.
        redraw = None
        for draw, blocked in zip(idx, forbidden):
            if not blocked:
                continue
            occupied = set(draw)
            if not occupied.intersection(blocked):
                continue
            if len(blocks)*n - len(blocked) < len(draw):
                raise ValueError('Insufficient distinct rows after reservations')
            if redraw is None:
                redraw = np.random.Generator(rng.bit_generator.jumped())
            occupied.update(blocked)
            for i in np.flatnonzero(np.isin(draw, list(blocked))):
                replacement = int(redraw.integers(len(blocks)*n))
                while replacement in occupied:
                    replacement = int(redraw.integers(len(blocks)*n))
                occupied.add(replacement)
                draw[i] = replacement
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
    def fit(model, meta, batch, probe, reserved=None):
        def step(m,inputs):
            b, reservation = inputs
            pool = {k:v[UNIFORM:] for k,v in b.items()}
            a=pool['action']
            errors=score(m.params,pool)
            proposal=select_indices('raw',a,errors,TARGETED)
            if mode=='uniform':
                choice = jnp.arange(TARGETED)
            elif mode=='raw':
                choice = proposal
            elif mode=='dependent':
                choice = select_dependent(net.apply(m.params,unpack(pool)),pool,TARGETED)
            elif mode=='meta':
                choice = select_meta(meta,a,errors,TARGETED)
            idx = jnp.concatenate((jnp.arange(UNIFORM),UNIFORM+choice))
            sub = {k:v[idx] for k,v in b.items()}
            difference = (~(choice[:,None]==proposal[None,:]).any(-1)).sum()
            if reservation is not None:
                archive, mask = reservation
                # Fill gaps between short clips in descending surprise order.
                rank = jnp.maximum(jnp.cumsum(~mask) - 1, 0)
                for k,v in sub.items():
                    keep = v[UNIFORM:][rank]
                    take = mask.reshape((TARGETED,) + (1,) * (v.ndim - 1))
                    tail = jnp.where(take, archive[k], keep)
                    sub[k] = jnp.concatenate((v[:UNIFORM], tail))
                difference = mask.sum()
            loss,grad=jax.value_and_grad(objective)(m.params,sub)
            return m.apply_gradients(grads=grad), (loss,a,sub['action'][UNIFORM:],errors,difference)
        before=score(model.params,probe)
        model,(loss,cand,picked,errors,changes) = jax.lax.scan(step,model,(batch,reserved))
        after=score(model.params,probe)
        count,means=action_surprise(cand.reshape(-1),errors.reshape(-1,len(GROUP_NAMES)))
        return model,dict(loss=loss.mean(),cand=count,chosen=jnp.bincount(picked.reshape(-1),length=17),
            group_total=means*count[:,None],changed=changes.sum(),probe_before=before.mean(0),probe_after=after.mean(0))
    return jax.jit(fit), jax.jit(lambda s,p,b,v:update_meta(s,p,b,v,forward))

def run(args):
    if args.episodic is not None and args.mode != 'raw':
        raise ValueError('All episodic arms use the standard surprise reference')
    if args.record and args.episodic != 'raw':
        raise ValueError('Record only the raw development stream')
    warmup = 2 if args.updates <= 12 else 32
    if (args.record or args.episodic not in (None, 'raw')) and args.updates <= warmup:
        raise ValueError('At least one rollout is required after warmup')
    probe_mode = args.episodic if args.episodic in ('random','disagreement') else 'off'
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
    if args.episodic is not None:
        cfg['EPISODIC_PROBE'] = probe_mode
    if not 2<=args.updates<=cfg['TOTAL_TIMESTEPS']//recipe.batch_steps:raise ValueError('bad budget')
    if args.episodes<1:raise ValueError('need a frozen evaluation')
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    def save(name,record):
        (out/name).write_text(json.dumps(record,indent=2,allow_nan=False))
    save('recipe.json',dict(config=cfg,mode=args.mode,world_reset='on_demand',updates=args.updates,episodes=args.episodes,
        episodic=args.episodic,reward_trigger=not args.no_reward_trigger,record=args.record,warmup=warmup,
        training_seed=args.seed,evaluation_seed=args.eval_seed,world_seed=args.seed*100+1,groups=GROUP_NAMES,probe_lanes=[0,1,2,3],
        test_lanes=[4,5,6,7],gpu=os.getenv('CUDA_VISIBLE_DEVICES')))
    net=BranchTransformer()
    p=net.init(jax.random.PRNGKey(args.seed*100+1),jnp.zeros((1,CONTEXT,OBS_SIZE)))
    model=TrainState.create(apply_fn=net.apply,params=p,tx=optax.adamw(.0003))
    fit,meta_update=make_fit(args.mode,net)
    meta=init_meta(jax.random.PRNGKey(args.seed*100+2)) if args.mode=='meta' else None
    memory = aux = writer = None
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
            if writer is not None:
                writer.append(factual)
            reserved = supervised = None
            diagnostics = {}
            if memory is not None:
                reserved, supervised, diagnostics, excluded = memory.advance(factual)
                batch = batches(replay, rng, excluded, memory.ring.t, 248)
            else:
                batch = batches(replay, rng)
            probe=rows(factual,0,4)
            model,stats=fit(model,meta,batch,probe,reserved)
            if meta is not None and u%4==0:
                pool={k:v[0,UNIFORM:] for k,v in batch.items()}
                meta=meta_update(meta,model.params,pool,probe)
            stats={k:v.tolist() for k,v in jax.device_get(stats).items()}
            if args.episodic is not None and u == warmup:
                enc = EventEncoder(model.params, seed=args.seed, reward_trigger=not args.no_reward_trigger)
                enc.calibrate(lanes(factual, 8))
                enc.save(out / 'events.npz')
                if args.record:
                    writer = StreamWriter(out / 'stream', runner[0], model, enc, args.seed)
                elif args.episodic != 'raw':
                    memory = Practice(enc, args.episodic, args.seed)
                    if memory.aux:
                        aux = init_aux(jax.random.PRNGKey(args.seed*100+3))
            if reserved is not None:
                if stats['changed'] != diagnostics['reserved_rows'] or sum(stats['chosen']) != FITS * TARGETED:
                    raise RuntimeError('Incorrect reserved replay count')
                stats.update(diagnostics)
            if supervised is not None:
                policy, aux, info = update_aux(runner[0], aux, supervised, 0.001)
                runner = (policy, *runner[1:])
                stats.update({'aux_' + k: v.tolist() for k,v in jax.device_get(info).items()})
                if not stats['aux_applied']:
                    raise RuntimeError('Invalid auxiliary update')
            if aux is not None:
                stats['aux_step'] = int(aux.step)
            if args.episodic is not None:
                stats['probe_count'] = int(metrics.get('training/probe_count', 0))
                if stats['probe_count'] != (124 if probe_mode != 'off' else 0):
                    raise RuntimeError('Unexpected exploration budget')
                if probe_mode != 'off':
                    for name in ('probe_disagreement', 'probe_max_disagreement'):
                        stats[name] = float(metrics['training/' + name])
            steps=u*recipe.batch_steps
            stats.update(steps=steps,elapsed=time.monotonic()-start,ratio_error=float(metrics['training/planner_ratio_error']))
            completed=int(factual['done'].sum())
            stats.update(n_ended=completed,active=float(metrics['training/planner_active_fraction']),
                mean_return=float(metrics['returned_episode_returns']) if completed else None,
                mean_length=float(metrics['returned_episode_lengths']) if completed else None)
            if meta is not None:
                stats.update(meta_step=int(meta.step),meta_skip=float(meta.params['skip']))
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
                if meta is not None:
                    (out/f'meta-{steps}.msgpack').write_bytes(serialization.to_bytes(jax.device_get(meta)))
                if aux is not None:
                    (out/f'aux-{steps}.msgpack').write_bytes(serialization.to_bytes(jax.device_get(aux)))
                if memory is not None:
                    save(f'memory-{steps}.json', memory.summary())
                if u==2:
                    from evaluate_reward_shaped_ppo import load_frozen_params
                    actual = load_frozen_params(ckpt)
                    for a,b in zip(jax.tree_util.tree_leaves(actual),jax.tree_util.tree_leaves(runner[0].params)):
                        np.testing.assert_allclose(a,b,rtol=0,atol=0)
                    print("Confirmed PPO roundtrip")
                conf=f'inference-{steps}.json'
                frozen = dict(cfg,BRANCH_MODEL=str(world),ONLINE_BRANCH_REPLAY=False)
                if args.episodic is not None:
                    frozen['EPISODIC_PROBE'] = 'off'
                save(conf,frozen)
    np.savez(out/'panel.npz',**{k:np.concatenate([b[k] for b in panel]) for k in panel[0]})
    if args.record:
        writer.close()
        print('Recorded development stream', out / 'stream', flush=True)
        return
    print('Frozen evaluation',steps)
    os.execv(sys.executable,[sys.executable,'-u',str(ROOT/'evaluate_reward_shaped_ppo.py'),
             '--checkpoint',str(ckpt),'--config-json',str(out/conf),'--out',str(out/'final_eval'),
             '--episodes',str(args.episodes),'--batch',str(min(32,args.episodes)),
             '--seed',str(args.eval_seed),'--temperature','1'])

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--preset',type=Path,default=ROOT/'experiments/ppo_presets/native_surprise_200m.json')
    ap.add_argument('--mode',choices=MODES,required=True)
    ap.add_argument('--episodic',choices=ARMS)
    ap.add_argument('--no-reward-trigger',action='store_true')
    ap.add_argument('--record',action='store_true')
    ap.add_argument('--seed',type=int,default=171)
    ap.add_argument('--eval-seed',type=int,default=2026121201)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--updates',type=int,default=2)
    ap.add_argument('--episodes',type=int,default=2)
    run(ap.parse_args())
