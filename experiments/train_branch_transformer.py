"""Fit the shared-encoder one-step transformer to real 17-way simulator branches."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState
from models.all_action_search import BranchTransformer, MOTION, SHARDS, shifted


def unpack(batch):
    terrain = jax.nn.one_hot(batch['root_terrain'],17)
    mobs = (batch['root_mob'][...,None] >> jnp.arange(4)) & 1
    grid = jnp.concatenate((terrain,mobs),-1).reshape(*terrain.shape[:2],1323)
    return jnp.concatenate((grid,batch['root_player']),-1)


def loss(params, apply_fn, batch):
    history = unpack(batch)
    out = apply_fn(params,history)
    return transition_losses(out,batch)


def transition_losses(out,batch):
    """Score predicted branches against aligned all-action or factual targets."""
    ce = optax.softmax_cross_entropy_with_integer_labels
    bce = optax.sigmoid_binary_cross_entropy
    delta = batch['delta']
    motion = (delta[...,None,:]==MOTION).all(-1).argmax(-1)
    player = batch['player']
    losses = dict(motion=ce(out['motion'],motion).mean(),
                  counts=ce(out['counts'],jnp.rint(10*player[...,:16]).astype(int)).mean(),
                  facing=ce(out['facing'],player[...,16:20].argmax(-1)).mean(),
                  sleep=bce(out['sleep'],player[...,21]).mean(),
                  light=jnp.square(out['light']-player[...,20]).mean(),
                  reward=optax.huber_loss(out['reward'],batch['reward']).mean(),
                  done=bce(out['done'],batch['done']).mean())
    for key,classes in [('terrain',17),('mob',16)]:
        previous,valid=shifted(batch['root_'+key][:,-1],motion)
        target=jnp.where(valid & (previous==batch[key]),classes,batch[key])
        losses[key]=ce(out[key],target).mean()
    return sum(losses.values()),losses


def train_step(state,batch):
    (_,losses),grad=jax.value_and_grad(loss,has_aux=True)(state.params,state.apply_fn,batch)
    grad,losses=jax.lax.pmean((grad,losses),'devices')
    return state.apply_gradients(grads=grad),losses


def run(args):
    shards=[args.examples/f'root_{2*i:04d}.npz' for i in range(args.shards)]
    chunks=[]
    for path in shards:
        with np.load(path) as z: chunks.append({k:z[k] for k in z.files})
    arrays={k:np.concatenate([x[k] for x in chunks]) for k in chunks[0]}
    lanes=len(chunks[0]['done'])
    if any(x['done'].shape!=(lanes,17) for x in chunks): raise ValueError('Inconsistent or partial shard')
    del chunks
    ids=np.arange(len(arrays['done']))
    # Each fixed environment lane has its own reset stream. Hold out every eighth lane.
    holdout=(ids % lanes) % 8 == 0
    train,valid=ids[~holdout],ids[holdout]
    net=BranchTransformer()
    params=net.init(jax.random.PRNGKey(args.seed),jnp.zeros((1,4,1364)))
    state=TrainState.create(apply_fn=net.apply,params=params,tx=optax.adamw(3e-4))
    devices=jax.local_devices()[:args.devices]
    if len(devices)!=args.devices or args.batch%len(devices): raise ValueError('Invalid device or batch count')
    if args.out.exists(): raise FileExistsError(args.out)
    state=jax.device_put_replicated(state,devices)
    update=jax.pmap(train_step,axis_name='devices',devices=devices)
    evaluate=jax.jit(lambda p,b:loss(p,net.apply,b)[1])
    rng=np.random.default_rng(args.seed)
    print(json.dumps(dict(training_roots=len(train),held_out_roots=len(valid),
                         actions_per_root=17,parameters=sum(x.size for x in jax.tree.leaves(params)),
                         initialization='fresh',seed=args.seed)),flush=True)
    best_loss=float('inf')
    for epoch in range(1,args.epochs+1):
        order=rng.permutation(train)
        for start in range(0,len(order),args.batch):
            ix=order[start:start+args.batch]
            if len(ix)<args.batch: ix=np.concatenate((ix,order[:args.batch-len(ix)]))
            batch={k:v[ix].reshape(len(devices),-1,*v.shape[1:]) for k,v in arrays.items()}
            state,values=update(state,batch)
        host_params=jax.device_get(jax.tree.map(lambda x:x[0],state.params))
        totals={}
        for start in range(0,len(valid),args.batch):
            ix=valid[start:start+args.batch]
            values=evaluate(host_params,{k:v[ix] for k,v in arrays.items()})
            for k,v in values.items(): totals[k]=totals.get(k,0.)+float(v)*len(ix)
        scores={k:v/len(valid) for k,v in totals.items()}
        total=sum(scores.values())
        if not np.isfinite(total): raise FloatingPointError(scores)
        print(json.dumps(dict(epoch=epoch,held_out=scores,loss=total)),flush=True)
        if total<best_loss:
            best_loss=total
            best=dict(version=1,params=host_params,epoch=epoch,training_roots=len(train),validation_loss=total)
    with NamedTemporaryFile(dir=args.out.parent) as f:
        f.write(serialization.msgpack_serialize(best))
        f.flush()
        os.link(f.name,args.out)
    print(json.dumps(dict(checkpoint=str(args.out),selected_epoch=best['epoch'])),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--examples',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--shards',type=int,default=SHARDS)
    ap.add_argument('--epochs',type=int,default=10)
    ap.add_argument('--seed',type=int,default=13101)
    ap.add_argument('--devices',type=int,default=4)
    ap.add_argument('--batch',type=int,default=128)
    run(ap.parse_args())
