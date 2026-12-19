"""Matched offline replay pilot on archived factual transitions from disjoint games."""
import argparse
import json
import sys
from pathlib import Path
from collections import defaultdict
from functools import partial

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

from experiments.train_branch_transformer import unpack, transition_losses
from experiments.branch_prediction_surprise import prediction_surprise
from models.all_action_search import BranchTransformer, MOTION, shifted

SHAPES = dict(terrain=(63,18), mob=(63,17), counts=(16,10), motion=(5,), facing=(4,),
              sleep=(), done=(), light=(), reward=())
SEED = 20261209
UPDATES = 600
WARMUP = 200
IRON_CRAFT = 13


def head(params, x):
    out = {k:(x @ v['kernel'] + v['bias']).reshape(len(x), *SHAPES[k]) for k,v in params.items()}
    out['light'] = jax.nn.sigmoid(out['light'])
    return out


def load_games(files, encode, *, train):
    rng = np.random.default_rng(SEED + int(train))
    parts = defaultdict(list)
    for i, file in enumerate(files):
        with np.load(file) as z:
            action, terrain, mob = z['act'], z['terrain'], z['mobs']
            player, delta, reward, done = z['player'], z['delta_xy'], z['reward'], z['done']
            n = len(action)
            random_rows = rng.choice(n, min(192, n), replace=False)
            uniform = np.zeros(n, bool)
            uniform[random_rows] = True
            damage = player[1:,12] < player[:-1,12]
            rows = np.flatnonzero(uniform if train else uniform | damage | (action==IRON_CRAFT) | (reward!=0))
            hist = np.maximum(0, rows[:,None] + np.arange(-3,1))
            aug = np.zeros((n+1,41),np.float32)
            aug[:,:22] = player
            aug[np.arange(1,n+1),22+action] = 1
            aug[1:,-2:] = delta
            quiet = ((delta==0).all(-1) & (((mob[:-1]^mob[1:])&1)!=0).any(-1)
                     & ~damage & (player[:-1,:12]==player[1:,:12]).all(-1)
                     & (terrain[:-1]==terrain[1:]).all(-1) & (reward==0) & ~done)
            record = dict(root_terrain=terrain[hist],root_mob=mob[hist],root_player=aug[hist],
                          action=action[rows], terrain=terrain[rows+1],mob=mob[rows+1],player=player[rows+1],
                          before=player[rows],delta=delta[rows],reward=reward[rows],done=done[rows],
                          world=np.full(len(rows),i),uniform=uniform[rows],quiet=quiet[rows],
                          damage=damage[rows],craft=player[rows+1,8]>player[rows,8])
            for k,v in record.items():
                parts[k].append(v)
    data={k:np.concatenate(v) for k,v in parts.items()}
    del parts
    features=[]
    for start in range(0,len(data['action']),512):
        ids=np.arange(start,min(start+512,len(data['action'])))
        padded=np.resize(ids,512)
        b={k:data[k][padded] for k in ('root_terrain','root_mob','root_player','action')}
        features.append(np.asarray(encode(b))[:len(ids)])
    data['x']=np.concatenate(features)
    del data['root_player']
    for k in ('root_terrain','root_mob'):
        data[k]=data[k][:,-1:].copy()
    return data


def loss_one(params,b):
    out=head(params,b['x'])
    def row_loss(row, targets):
        preds=jax.tree_util.tree_map(lambda a:a[None,None],row)
        actual={k:(v[None] if k.startswith('root_') else v[None,None]) for k,v in targets.items()}
        return transition_losses(preds,actual)[0]
    return jax.vmap(row_loss)(out,b)


@jax.jit
def fit(state, batch, masks):
    def objective(params):
        losses=jax.vmap(loss_one,in_axes=(0,None))(params,batch)
        return jnp.sum((losses*masks).sum(1)/jnp.maximum(masks.sum(1),1))
    return state.apply_gradients(grads=jax.grad(objective)(state.params))


def js(p):
    # Mean KL from each head to their pooled forecast, for every categorical field.
    mean = p.mean(0)
    return (p*(jnp.log(jnp.maximum(p,1e-12))-jnp.log(jnp.maximum(mean,1e-12)))).sum(-1).mean(0)


def grid_probabilities(logits, old, motion):
    # Compare distributions over actual tile IDs, marginalizing the copy token.
    classes=logits.shape[-1]-1
    probs=jax.nn.softmax(logits,-1)
    explicit=jax.nn.softmax(logits[...,:classes],-1)
    possible=jnp.broadcast_to(jnp.arange(5),(len(logits),5))
    src,inside=shifted(old,possible)
    filled=probs[:,None,:,:classes]+probs[:,None,:,classes,None]*jax.nn.one_hot(src,classes)
    return (motion[:,:,None,None]*jnp.where(inside[...,None],filled,explicit[:,None])).sum(1)


@partial(jax.jit, static_argnames=('mode',))
def priority(params,b,mode):
    if mode=='surprise':
        p=jax.tree_util.tree_map(lambda x:x[0],params)
        return prediction_surprise(head(p,b['x']),b)
    preds=jax.vmap(head,in_axes=(0,None))(params,b['x'])
    soft=lambda k:jax.nn.softmax(preds[k],-1)
    score=js(soft('counts')).max(-1)+js(soft('motion'))+js(soft('facing'))
    for k in ('done','sleep'):
        p=jax.nn.sigmoid(preds[k])
        score+=js(jnp.stack([1-p,p],-1))
    for k in ('mob','terrain'):
        p=jax.vmap(grid_probabilities,in_axes=(0,None,0))(preds[k],b['root_'+k][:,-1],soft('motion'))
        score+=jax.lax.top_k(js(p),4)[0].mean(-1)
    return score+preds['light'].std(0)+preds['reward'].std(0)


@jax.jit
def forecast(params,b):
    out=jax.vmap(head,in_axes=(0,None))(params,b['x'])
    counts=jax.nn.softmax(out['counts'],-1).mean(0)
    before=jnp.rint(10*b['before'])
    damage=(counts[:,12]*(jnp.arange(10)<before[:,12,None])).sum(-1)
    craft=(counts[:,8]*(jnp.arange(10)>before[:,8,None])).sum(-1)
    return damage,craft,out['reward'].mean(0)


def model_batch(data,idx):
    return {k:data[k][idx] for k in ('root_terrain','root_mob','terrain','mob','action','delta','player','reward','done','x')}


def evaluate(params,data):
    parts=[]
    for start in range(0,len(data['x']),256):
        ids=np.arange(start,min(start+256,len(data['x'])))
        ix=np.resize(ids,256)
        parts.append(np.stack(forecast(params,{k:data[k][ix] for k in ('x','before')}),axis=-1)[:len(ids)])
    damage,craft,r=np.concatenate(parts).T
    uniform=data['uniform']
    changed=data['reward']!=0
    craft_action=data['action']==IRON_CRAFT
    def avg(x,m):
        return {'n':int(m.sum()),'mean':float(x[m].mean()) if m.any() else None}
    return dict(damage_positive_brier=avg((damage-1)**2,data['damage']),
                damage_negative_brier=avg(damage**2,uniform&~data['damage']),
                craft_positive_brier=avg((craft-1)**2,craft_action&data['craft']),
                craft_negative_brier=avg(craft**2,craft_action&~data['craft']),
                nonzero_reward_mae=avg(np.abs(r-data['reward']),changed),
                zero_reward_mae=avg(np.abs(r),uniform&~changed),
                uniform_reward_mae=avg(np.abs(r-data['reward']),uniform))


def main():
    archive=ROOT/'concept_mapping/runs/rare_branch_search_200m/data'
    ckpt=ROOT/'concept_mapping/runs/online_outcome_pair_200m/uniform/world-50003968.msgpack'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--hybrid',action='store_true',
                        help='Compare raw surprise and 16/16 hybrid on a separate test panel.')
    args=parser.parse_args()
    params=serialization.msgpack_restore(ckpt.read_bytes())['params']
    model=BranchTransformer()
    encode=jax.jit(lambda b:model.apply(params,unpack(b),feature_actions=b['action']))
    files=sorted(archive.glob('seed_*.npz'))
    assert [int(f.stem[5:]) for f in files]==list(range(781000,782408))
    train=load_games(files[:896],encode,train=True)
    test_files=files[896:1152] if args.hybrid else files[-256:]
    test=load_games(test_files,encode,train=False)
    print('Training and held-out rows encoded',len(train['x']),len(test['x']),flush=True)
    modes=('surprise','hybrid') if args.hybrid else ('surprise','disagreement')
    seeds=range(SEED,SEED+3) if args.hybrid else [SEED]
    runs=[compare(params,train,test,seed,modes,ckpt.name) for seed in seeds]
    result=dict(test_first_world=test_files[0].stem,test_last_world=test_files[-1].stem,runs=runs) if args.hybrid else runs[0]
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('Saved',args.out,flush=True)


def compare(params,train,test,seed,modes,checkpoint):
    rng=np.random.default_rng(seed)
    original={k:params['params'][k] for k in SHAPES}
    init=jax.tree_util.tree_map(lambda a:np.stack([a+rng.normal(0,.005,a.shape).astype(np.float32) for _ in range(3)]),original)
    masks=rng.random((3,896))<.70
    wm=TrainState.create(params=init,tx=optax.adamw(3e-4),apply_fn=head)
    def step(state,idx):
        return fit(state,model_batch(train,idx),masks[:,train['world'][idx]])
    for _ in range(WARMUP):
        wm=step(wm,rng.integers(len(train['x']),size=128))
    result=dict(checkpoint=checkpoint,training_worlds=896,test_worlds=256,training_rows=len(train['x']),
                seed=seed,warmup=WARMUP,updates=UPDATES,initial=evaluate(wm.params,test),arms={})
    print('Warmup complete',flush=True)
    states={k:wm for k in modes}
    totals={k:defaultdict(int) for k in (*states,'candidate_pool')}
    for i in range(UPDATES):
        uniform=rng.integers(len(train['x']),size=96)
        cand=rng.integers(len(train['x']),size=256)
        cb=model_batch(train,cand)
        selected={'candidate_pool':cand}
        for mode,state in states.items():
            ranking_mode='surprise' if mode=='hybrid' else mode
            scores=np.asarray(priority(state.params,cb,ranking_mode))
            if not np.isfinite(scores).all():raise FloatingPointError(mode)
            rank=np.argsort(-scores,kind='stable')
            if mode=='hybrid':
                first=rank[:16]
                disagreement=np.asarray(priority(state.params,cb,'disagreement'))
                if not np.isfinite(disagreement).all():raise FloatingPointError(mode)
                remaining=np.argsort(-disagreement,kind='stable')
                second=remaining[~np.isin(cand[remaining],cand[first])][:16]
                rank=np.concatenate([first,second])
            idx=cand[rank[:32]]
            states[mode]=step(state,np.concatenate([uniform,idx]))
            selected[mode]=idx
        for key,idx in selected.items():
            t=totals[key]
            t['rows']+=len(idx)
            for f in ('quiet','damage','craft'):
                t[f]+=int(train[f][idx].sum())
            t['reward']+=int(np.count_nonzero(train['reward'][idx]))
        if (i+1)%200==0:print('Matched updates',i+1,flush=True)
    result['selection_counts']=totals
    for mode,state in states.items():
        result['arms'][mode]=evaluate(state.params,test)
    return result


if __name__=='__main__':
    main()
