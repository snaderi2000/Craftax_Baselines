"""Isolated, disposable benchmark of the actual native raw-surprise update.
Use --shape-check for CPU testing. Run GPU timings only through check_gpu.sh.
"""
import argparse, contextlib, json, os, statistics, time, hashlib
from pathlib import Path
from collections import deque

import jax
import jax.numpy as jnp
import numpy as np
import optax
import ppo_rnn_og as ppo
from flax.training.train_state import TrainState
from experiments import train_200m as original
from models.clean_search import BranchTransformer,CONTEXT,OBS_SIZE

HERE=Path(__file__).resolve().parent

def build(mode):
    cfg=json.loads((HERE/'reset_recipe.json').read_text())['config']
    assert cfg['NUM_ENVS']==256 and cfg['NUM_STEPS']==64 and cfg['ONLINE_BRANCH_REPLAY']
    assert not cfg['SAVE_POLICY'] and not cfg['USE_WANDB'] and not cfg['USE_OPTIMISTIC_RESETS']
    train=ppo.make_train(cfg,on_demand_resets=(mode=='on_demand'))
    key=jax.random.split(jax.random.PRNGKey(cfg['SEED']),1)[0]
    init=jax.jit(train)
    start=lambda:init(key)
    advance=jax.jit(lambda runner,params:train(key,(runner,params)))
    net=BranchTransformer()
    def create():
        p=net.init(jax.random.PRNGKey(17001),jnp.zeros((1,CONTEXT,OBS_SIZE)))
        return TrainState.create(apply_fn=net.apply,params=p,tx=optax.adamw(.0003))
    fit,_=original.make_fit('raw',net)
    return start,advance,create,fit

def abstract(mode):
    start,advance,create,fit=build(mode)
    runner=jax.eval_shape(start)
    world=jax.eval_shape(create)
    new,m,record=jax.eval_shape(advance,runner,world.params)
    assert record['action'].shape==(64,256)
    assert record['root_player'].shape==(64,256,4,22)
    def spec(shape):
        return {k:jax.ShapeDtypeStruct(shape+x.shape[2:],x.dtype) for k,x in record.items()}
    wm,s=jax.eval_shape(fit,world,None,spec((4,352)),spec((256,)))
    assert s['chosen'].shape==(17,) and wm.step.shape==()
    print('Traced full update',mode,'observation',new[2].shape,'replay bytes',sum(x.size*x.dtype.itemsize for x in record.values()))

def run(a):
    if a.shape_check:
        for mode in ('original','on_demand'):abstract(mode)
        return
    if jax.default_backend()!='gpu' or len(jax.devices())!=1 or os.getenv('CRAFTAX_BENCH_LOCK')!='held':
        raise RuntimeError('Launch via check_gpu.sh on a reserved single GPU')
    if not a.out or a.samples<2 or a.samples>256:raise ValueError('Provide --out and 2..256 samples')
    if a.out.exists():raise FileExistsError(a.out)
    start,advance,create,fit=build(a.mode)
    t0=time.monotonic()
    world=create()
    runner=start()
    # At 611 updates, image-value scoring is fully on. This models the steady
    # computation path, not the quality or distribution of a trained policy.
    runner=(*runner[:-1],jnp.asarray(611,jnp.int32))
    rng=np.random.default_rng(17001)
    replay=deque(maxlen=8)
    layout=original.rows
    draw=original.batches
    results=[]
    def tick():
        nonlocal runner,world
        t=[time.perf_counter()]
        runner,metrics,data=advance(runner,world.params)
        if a.split:jax.block_until_ready((runner,metrics,data))
        t.append(time.perf_counter())
        data=jax.device_get(data)
        t.append(time.perf_counter())
        replay.append(layout(data,8,None))
        batch=draw(replay,rng)
        probe=original.rows(data,0,4)
        t.append(time.perf_counter())
        if a.split:
            batch,probe=jax.block_until_ready(jax.device_put((batch,probe)))
        t.append(time.perf_counter())
        world,stats=fit(world,None,batch,probe)
        stats=jax.device_get(stats)
        ratio=float(metrics['training/planner_ratio_error'])
        if ratio>1.e-3 or not np.isfinite(ratio) or not np.isfinite(stats['loss']):raise ValueError('PPO or fit failure')
        jax.block_until_ready((world,runner))
        t.append(time.perf_counter())
        values=dict(total_ms=(t[-1]-t[0])*1000,loss=float(stats['loss']),ratio=ratio,ended=int(data['done'].sum()))
        if a.split:
            values.update(dict(zip(('rollout_ppo_ms','device_to_host_ms','host_batch_ms','host_to_device_ms','world_fit_stats_ms'),(np.diff(t)*1000).tolist())))
        return values
    for _ in range(10):tick()
    warm=time.monotonic()-t0
    print('Warmup seconds',round(warm,2),flush=True)
    ctx=jax.profiler.trace(str(a.trace)) if a.trace else contextlib.nullcontext()
    with ctx:
        for i in range(a.samples):
            with jax.profiler.StepTraceAnnotation('native_update',step_num=i):
                results.append(tick())
    digest=hashlib.sha256()
    for value in jax.tree_util.tree_leaves(jax.device_get((runner,world))):
        digest.update(np.asarray(value).tobytes())
    medians={k:statistics.median(r[k] for r in results) for k in results[0] if k.endswith('_ms')}
    result=dict(mode=a.mode,devices=str(jax.devices()),split=a.split,median_ms=medians,
                trace_enabled=bool(a.trace),samples=results,warmup_sec=warm,final_state_sha256=digest.hexdigest(),
                steps_per_second=16384*1000/medians['total_ms'])
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(medians,'final state SHA256',digest.hexdigest())

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--shape-check',action='store_true')
    p.add_argument('--mode',choices=['original','on_demand'],default='original')
    p.add_argument('--samples',type=int,default=64)
    p.add_argument('--split',action='store_true')
    p.add_argument('--out',type=Path)
    p.add_argument('--trace',type=Path)
    run(p.parse_args())
