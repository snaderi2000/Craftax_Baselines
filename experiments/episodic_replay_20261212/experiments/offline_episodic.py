"""Compare replay interventions on a single development stream, with no environment steps."""
import argparse
from collections import Counter, deque
import json
from pathlib import Path
import time
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import numpy as np
import optax
from experiments.episodic_memory import Ring, Practice, pack, lanes, native
from experiments.train_200m import rows, batches, make_fit, make_train, ROOT
from experiments.stream import StreamReader
from experiments import fewshot
from models.clean_search import BranchTransformer, CONTEXT, OBS_SIZE, unpack, transition_losses
from models.sequence_aux import init_aux, update_aux, eval_aux

ARMS = ('raw','protected','window','chain','shuffle','contrast')


def frozen(reader):
    cfg = json.loads((ROOT/'reset_recipe.json').read_text())['config']
    cfg.update(SEED=reader.seed,EPISODIC_PROBE='off')
    # Abstract initialization restores the optimizer tree without generating any worlds.
    init = make_train(cfg,on_demand_resets=True)
    policy = jax.eval_shape(init,jax.random.PRNGKey(reader.seed))[0]
    policy = jax.tree_util.tree_map(lambda v:np.zeros(v.shape,v.dtype),policy)
    net=BranchTransformer()
    params=net.init(jax.random.PRNGKey(0),jnp.zeros((1,CONTEXT,OBS_SIZE)))
    model=TrainState.create(apply_fn=net.apply,params=params,tx=optax.adamw(.0003))
    return reader.restore(policy,model)


@jax.jit
def encode(policy,obs,reset):
    inputs=(obs.swapaxes(0,1),reset.swapaxes(0,1))
    return policy.apply_fn(policy.params,jnp.zeros((len(obs),256)),inputs,return_memory=True)[-1][-1]


@jax.jit
def wm_loss(model,b):
    output=model.apply_fn(model.params,unpack(b),selected_actions=b['action'])
    return transition_losses(output,b)[0]


def panels(reader,policy,out):
    # Systematic subsample, independent of whether the future contains an event.
    ring=Ring(reader.encoder,offset=0)
    held,wm,features=[],[],[]
    observed = {}
    for i,block in enumerate(reader):
        tags=ring.push(block)
        # Account for events between systematic few-shot anchors when selecting negatives.
        for j,b in zip(*np.where(tags['event']>=0)):
            episode=int(ring.get('start',ring.t-reader.steps+j,b))*reader.lanes+int(b)
            observed[episode]=observed.get(episode,0)|(1<<int(tags['event'][j,b]))
        wm.append(rows({k:v[::4] for k,v in block.items()},4,8))
        samples=[]
        for end in range(ring.t-reader.steps+15,ring.t,16):
            t=end-15
            for b in range(4,reader.lanes):
                if ring.first(end,b)>t:
                    continue
                samples.append((t,b,end))
        if samples:
            data={}
            for key,size in [('x',32),('short',4)]:
                prefixes=[ring.prefix(t,b,sparse=False,length=size) for t,b,_ in samples]
                frames={k:np.stack([f[k] for f,_ in prefixes]) for k in prefixes[0][0]}
                obs=native(frames)
                res=np.stack([r for _,r in prefixes])
                pad=(reader.lanes-4)*(reader.steps//16)-len(obs)
                data[key]=np.asarray(encode(policy,np.pad(obs,((0,pad),(0,0),(0,0))),
                                               np.pad(res,((0,pad),(0,0)))))[:len(obs)]
            data.update(event=np.array([ring.get('event',e,b) for t,b,e in samples]),
                        episode=np.array([ring.get('start',t,b)*reader.lanes+b for t,b,_ in samples]),
                        context=np.array([ring.get('context',t,b) for t,b,_ in samples]),
                        lane=np.array([b for _,b,_ in samples]))
            features.append(data)
        # Forecast each lane on the same decision grid. Wait for outcomes or a real terminal.
        delay=min(1024,reader.steps*len(reader))
        t=ring.t-delay
        if t>=0:
            for b in range(4,8):
                ends=np.flatnonzero(ring.get('done',np.arange(t,ring.t),b))
                end=int(t+ends[0]) if len(ends) else ring.t-1
                held.append(ring.example(t,b,end,False))
    if not features or not held:
        raise ValueError('stream too short for test panels')
    features={k:np.concatenate([r[k] for r in features]) for k in features[0]}
    features['episode_events']=np.array([observed.get(int(e),0) for e in features['episode']],np.uint64)
    for split,mask in [('train',features['lane']>=8),('test',features['lane']<8)]:
        np.savez(out/(split+'.npz'),**{k:v[mask] for k,v in features.items() if k!='lane'})
    return held,wm


def forecasts(policy,aux,held):
    accum=np.zeros((4,4))
    for start in range(0,len(held),64):
        batch,_=pack(held[start:start+64])
        p=np.clip(np.asarray(eval_aux(policy,aux,batch)['prob']),1e-6,1-1e-6)
        y=batch['labels']
        valid=batch['mask'][...,None]
        bits=-np.where(y>0,np.log2(p),np.log2(1-p))
        accum+=np.stack([(v*valid).sum(axis=(0,2)) for v in
                         (np.ones_like(y),bits,(p-y)**2,y)],1)
    return [dict(n=int(n),bits=loss/n if n else None,brier=sq/n if n else None,positive=int(pos))
            for n,loss,sq,pos in accum]


def compare(data,out,no_reward_trigger):
    reader=StreamReader(data)
    reader.encoder.reward_trigger=not no_reward_trigger
    out.mkdir(parents=True,exist_ok=False)
    p0,m0=frozen(reader)
    held,wm=panels(reader,p0,out)
    few=fewshot.evaluate(out,seed=reader.seed)
    (out/'fewshot.json').write_text(json.dumps(few,indent=2,allow_nan=False))
    fit,_=make_fit('raw',BranchTransformer())
    result=dict(seed=reader.seed,reward_trigger=not no_reward_trigger,blocks=len(reader),
                holdout_lanes=[4,5,6,7],horizons=[16,64,256,1024],arms={})
    for arm in ARMS:
        policy,model=p0,m0
        aux=init_aux(jax.random.PRNGKey(reader.seed*100+3))
        memory=None if arm=='raw' else Practice(reader.encoder,arm,reader.seed)
        rng=np.random.default_rng(reader.seed*100+1)
        replay=deque(maxlen=8)
        total=Counter()
        started=time.monotonic()
        for u,block in enumerate(reader,1):
            replay.append(rows(block,8,None))
            # Only tiny CPU fixtures need multiple blocks to populate the draw.
            if len(replay)*len(replay[0]['action'])<384:
                continue
            res,examples,info,exclude=None,None,{},()
            if memory is not None:
                res,examples,info,exclude=memory.advance(block)
                total.update({k:v for k,v in info.items() if k not in ('longest_span','pending')})
            batch=batches(replay,rng,exclude,memory.ring.t if memory else 0,reader.lanes-8)
            model,stats=fit(model,None,batch,rows(block,0,4),res)
            if examples is not None:
                policy,aux,metrics=update_aux(policy,aux,examples,0.001)
                if not bool(metrics['applied']):
                    raise FloatingPointError('auxiliary update rejected')
            total['fits']+=4
            if not np.isfinite(float(stats['loss'])):
                raise FloatingPointError('nonfinite model loss')
        if not total['fits']:
            raise ValueError('no model fits')
        report=dict(totals=dict(total),seconds=time.monotonic()-started,
                    world_loss=float(np.mean([float(wm_loss(model,b)) for b in wm])),
                    head_steps=int(aux.step))
        if memory is not None:
            report['events']=memory.summary()
        if int(aux.step):
            report['forecast']=forecasts(policy,aux,held)
        result['arms'][arm]=report
        print(arm,total['fits'],'fits, held-out loss',report['world_loss'],'head steps',report['head_steps'])
    checks = result['arms']
    if checks['chain']['events']!=checks['shuffle']['events']:
        raise AssertionError('link control diverged in exposure')
    if len({r['totals']['fits'] for r in checks.values()})!=1:
        raise AssertionError('unequal fit counts')
    (out/'results.json').write_text(json.dumps(result,indent=2,allow_nan=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--no-reward-trigger',action='store_true')
    args=parser.parse_args()
    compare(**vars(args))
