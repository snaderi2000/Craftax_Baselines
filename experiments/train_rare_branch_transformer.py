"""Train a one-step branch model from scratch with per-achievement sampling retirement."""
import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from flax.training.train_state import TrainState

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from craftax.craftax_classic.constants import Action, Achievement, BlockType
from experiments.train_branch_transformer import loss, transition_losses, unpack
from models.all_action_search import BranchTransformer, decode, grid_codes

# For EAT_PLANT the observable effect is ripe -> unripe at the facing tile.
TARGETS = {
    'collect_diamond': (Achievement.COLLECT_DIAMOND, Action.DO, 4),
    'eat_plant': (Achievement.EAT_PLANT, Action.DO, None),
    'make_iron_pickaxe': (Achievement.MAKE_IRON_PICKAXE, Action.MAKE_IRON_PICKAXE, 8),
    'make_iron_sword': (Achievement.MAKE_IRON_SWORD, Action.MAKE_IRON_SWORD, 11),
}
FACING = np.array([30, 32, 22, 40])
NEIGHBORS = [21, 22, 23, 30, 32, 39, 40, 41]
ROOT_KEYS = ('root_terrain', 'root_mob', 'root_player')


class Traces:
    """Frame-aligned buffers. Before-action context pads only within the same world."""

    def __init__(self, paths, rng):
        self.pools = {name: [[], []] for name in TARGETS}
        buffers = {k: [] for k in ('terrain','mob','player','action','reward','done','start')}
        self.uniform = []
        offset = 0
        for path in paths:
            with np.load(path) as z:
                action, unlock, terrain = z['act'], z['new_achievements'], z['terrain']
                player, delta, reward = z['player'], z['delta_xy'], z['reward']
                n = len(action)
                assert n > 0 and len(player) == n + 1 and not z['done'][:-1].any()
                current = player[:-1]
                near_tiles = terrain[:-1, NEIGHBORS]
                prereqs = (current[:,:4] > .05).sum(1) + (near_tiles == 11).any(1) + (near_tiles == 12).any(1)
                for name, (achievement, act, column) in TARGETS.items():
                    event = unlock[:,achievement.value]
                    first = np.flatnonzero(event)
                    assert len(first) <= 1 and (action[first] == act.value).all()
                    if len(first):
                        t = first[0]
                        if column is None:
                            cell = FACING[current[t,16:20].argmax()]
                            assert terrain[t,cell] == 16 and terrain[t+1,cell] == 15
                        else:
                            assert player[t+1,column] > current[t,column]
                        self.pools[name][0].append(offset+t)
                    # Before first achievement; other rewarding DO outcomes are not failed rewards.
                    candidate = (action == act.value) & ~event & (reward < .5)
                    if len(first):
                        candidate[first[0]:] = False
                    if act == Action.DO:
                        visible = (terrain[:-1] == (10 if column == 4 else 15)).any(1)
                        if column is None:
                            visible |= (terrain[:-1] == BlockType.RIPE_PLANT.value).any(1)
                        candidate &= visible
                    else:
                        candidate &= prereqs >= 4
                    ids = np.flatnonzero(candidate)
                    if len(ids):
                        # One hard comparison per world, avoiding overweighting repeated attempts.
                        self.pools[name][1].append(offset+rng.choice(ids))
                augmented = np.zeros((n+1,41),np.float32)
                augmented[:,:22] = player
                augmented[np.arange(1,n+1),22+action.astype(int)] = 1
                augmented[1:,-2:] = delta
                buffers['terrain'].append(terrain)
                buffers['mob'].append(z['mobs'])
                buffers['player'].append(augmented)
                buffers['start'].append(np.full(n+1,offset,np.int32))
                for key, value in [('action',action), ('reward',reward), ('done',z['done'])]:
                    buffers[key].append(np.append(value,np.zeros(1,value.dtype)))
                self.uniform.append(np.arange(offset,offset+n,dtype=np.int32))
                offset += n+1
        self.frames = {k:np.concatenate(v) for k,v in buffers.items()}
        self.uniform = np.concatenate(self.uniform)
        self.pools = {k:tuple(np.asarray(x,dtype=np.int32) for x in pair) for k,pair in self.pools.items()}

    def add_craft_misses(self, probes, mask):
        # Each probe supplies a real four-frame history and a one-step branch.
        # Only the fourth frame has an action label and enters the uniform pool.
        for index, name in enumerate(('make_iron_pickaxe','make_iron_sword')):
            action = TARGETS[name][1].value
            n = int(mask.sum())
            start = len(self.frames['action']) + 5*np.arange(n,dtype=np.int32)
            player = np.zeros((n,5,41),np.float32)
            player[:,:4] = probes['root_player'][mask]
            player[:,4,:22] = probes['player'][mask,index]
            player[:,4,22+action] = 1
            player[:,4,-2:] = probes['delta'][mask,index]
            added = dict(player=player,start=np.repeat(start[:,None],5,axis=1))
            for key in ('terrain','mob'):
                added[key] = np.concatenate((probes['root_'+key][mask],probes[key][mask,index,None]),axis=1)
            for key, val in [('action',action),('reward',probes['reward'][mask,index]),('done',probes['done'][mask,index])]:
                added[key] = np.zeros((n,5),self.frames[key].dtype)
                added[key][:,3] = val
            for key, val in added.items():
                self.frames[key] = np.concatenate((self.frames[key],val.reshape((-1,*val.shape[2:]))))
            ids = start+3
            self.uniform = np.concatenate((self.uniform,ids))
            pos, neg = self.pools[name]
            self.pools[name] = pos,np.concatenate((neg,ids))

    def batch(self, ids):
        f = self.frames
        h = np.maximum(ids[:,None]+np.arange(-3,1), f['start'][ids,None])
        after = ids[:,None]+1
        return dict(root_terrain=f['terrain'][h],root_mob=f['mob'][h],root_player=f['player'][h],
                    terrain=f['terrain'][after],mob=f['mob'][after],player=f['player'][after,:22],
                    delta=f['player'][after,-2:],reward=f['reward'][ids,None],done=f['done'][ids,None],
                    action=f['action'][ids].astype(np.int32))


def draw(traces, active, rng):
    if not active:
        return rng.choice(traces.uniform,32)
    # 16 uniform factual rows; 8 positive/8 near-miss rows across unmastered tasks.
    pairs = [traces.pools[k] for k in rng.choice(active,8)]
    return np.concatenate((rng.choice(traces.uniform,16), [rng.choice(p[0]) for p in pairs],
                           [rng.choice(p[1]) for p in pairs]))


def update_mastery(metrics, streaks, graduated, step, reactivate=False):
    for name, m in metrics.items():
        sufficient = min(m['positive_n'],m['negative_n']) >= 32
        if reactivate and sufficient and (m['joint_recall'] < .80 or m['false_positive_rate'] > .10):
            graduated.pop(name,None)
        passes = (sufficient and
                  m['joint_recall'] >= .90 and m['false_positive_rate'] <= .05)
        streaks[name] = streaks[name]+1 if passes else 0
        if name not in graduated and streaks[name] >= 2:
            graduated[name] = step


def train_step(state, original, factual):
    def objective(params):
        h = jnp.concatenate((unpack(original),unpack(factual)))
        outputs = state.apply_fn(params,h)
        n = original['reward'].shape[0]
        all_actions = jax.tree.map(lambda v:v[:n],outputs)
        chosen = jax.tree.map(lambda v:v[n+jnp.arange(len(factual['action'])), factual['action']][:,None],outputs)
        return .5*(transition_losses(all_actions,original)[0] + transition_losses(chosen,factual)[0])
    value,grad = jax.value_and_grad(objective)(state.params)
    return state.apply_gradients(grads=grad),value


def metrics(traces, params, predict):
    result = {}
    for name, (_, _, column) in TARGETS.items():
        counts = []
        for ids in traces.pools[name]:
            decisions = []
            for start in range(0,len(ids),64):
                part = ids[start:start+64]
                batch = traces.batch(np.resize(part,64))
                r,counts_next,tiles = jax.device_get(predict(params, {k:batch[k] for k in ROOT_KEYS}, batch['action']))
                current = batch['root_player'][:,-1]
                if column is None:
                    facing = FACING[current[:,16:20].argmax(-1)]
                    pos = np.arange(len(facing)), facing
                    effect = (batch['root_terrain'][:,-1][pos] == 16) & (tiles[pos] == 15)
                else:
                    effect = counts_next[:,column] > np.rint(10*current[:,column])
                decisions.extend(np.stack((effect, r>.5),1)[:len(part)])
            counts.append(np.asarray(decisions))
        pos, neg = counts
        result[name] = dict(positive_n=len(pos),negative_n=len(neg),joint_recall=float(pos.all(1).mean()),
                            false_positive_rate=float(neg.any(1).mean()))
    return result


def main(args):
    paths = sorted((args.study/'data').glob('seed_*.npz'))
    assert [p.stem for p in paths] == [f'seed_{i}' for i in range(781000,782408)]
    splits = [paths[:896],paths[896:1152],paths[1152:]]
    train, valid, test = [Traces(split,np.random.default_rng(9090+i)) for i,split in enumerate(splits)]
    with np.load(args.study/'craft_misses.npz') as z:
        probes=dict(z)
    seeds=probes['seed']
    assert len(np.unique(seeds))==len(seeds) and np.all((seeds>=795000)&(seeds<796024))
    for split,mask in zip((train,valid,test),(seeds<795640,(seeds>=795640)&(seeds<795832),seeds>=795832)):
        split.add_craft_misses(probes,mask)
    pool_counts = [{k:[len(v) for v in pair] for k,pair in s.pools.items()} for s in (train,valid,test)]
    print('positive and negative world counts',pool_counts,flush=True)
    assert all(min(counts)>=32 for split in pool_counts for counts in split.values())
    chunks = []
    for i in range(800):
        with np.load(args.branches/f'root_{2*i:04d}.npz') as z:
            chunks.append({k:z[k] for k in z.files})
    roots = {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    del chunks
    ids = np.arange(len(roots['done']))
    assert len(ids)==51200
    source_train, source_valid = ids[ids%8!=0],ids[ids%8==0]
    rng = np.random.default_rng(13101)
    net = BranchTransformer()
    params = net.init(jax.random.PRNGKey(13101),jnp.zeros((1,4,1364)))
    state = TrainState.create(apply_fn=net.apply,params=params,tx=optax.adamw(3e-4))
    update = jax.jit(train_step)
    @jax.jit
    def predict(params,inputs,actions):
        history=unpack(inputs)
        out=net.apply(params,history)
        obs, rewards, _=decode(out,history)
        ix=jnp.arange(len(actions)),actions
        return rewards[ix],out['counts'][ix].argmax(-1),grid_codes(obs[ix])[0]
    eval_loss = jax.jit(lambda p,b:loss(p,net.apply,b)[0])
    streaks = dict.fromkeys(TARGETS,0)
    graduated = {}
    output = args.output_dir or args.study
    output.mkdir(exist_ok=True,parents=True)
    priority = None
    if args.replay == 'error':
        from experiments.branch_error_replay import ErrorReplay
        priority = ErrorReplay(roots,source_train,train,net,args.policy_dir)
    log = output/'mastery.jsonl'
    with log.open('x') as f:
        for step in range(1,args.updates+1):
            active=[k for k in TARGETS if k not in graduated]
            if priority is None:
                original_ix=rng.choice(source_train,32)
                factual_ix=draw(train,active,rng)
            else:
                original_ix,factual_ix=priority.sample(step,state.params,rng)
            original={k:v[original_ix] for k,v in roots.items()}
            state,value=update(state,original,train.batch(factual_ix))
            if step%500==0 or step==args.updates:
                if not np.isfinite(float(value)):raise FloatingPointError(step)
                report=metrics(valid,state.params,predict)
                record=dict(step=step,validation=report,loss=float(value))
                if priority is None:
                    update_mastery(report,streaks,graduated,step,reactivate=args.replay=='reactivate')
                    record.update(active_next=[k for k in TARGETS if k not in graduated],retired_at=graduated)
                else:
                    record['replay']=priority.stats
                f.write(json.dumps(record)+'\n'); f.flush()
                print(step,{k:(round(v['joint_recall'],3),round(v['false_positive_rate'],3)) for k,v in report.items()},
                      'retired',graduated,flush=True)
    final=metrics(test,state.params,predict)
    ordinary=np.mean([float(eval_loss(state.params,{k:v[part] for k,v in roots.items()}))
                      for part in np.array_split(source_valid,100)])
    report=dict(seed=13101,updates=args.updates,initialization='random',ordinary_holdout_loss=float(ordinary),
                data_world_counts=[len(p) for p in splits],pool_counts=pool_counts,retired_at=graduated,
                held_out_worlds=final,uniform_real_transitions=len(train.uniform),ordinary_training_roots=len(source_train))
    report['sampler']=args.replay
    (output/'world_model_results.json').write_text(json.dumps(report,indent=2)+'\n')
    dest=output/'transformer.msgpack'
    temp=dest.with_suffix('.tmp')
    temp.write_bytes(serialization.msgpack_serialize(dict(version=1,params=jax.device_get(state.params),steps=args.updates)))
    temp.replace(dest)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    parser.add_argument('--branches',type=Path,required=True)
    parser.add_argument('--updates',type=int,default=16000)
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--replay',choices=('retire','reactivate','error'),default='retire')
    parser.add_argument('--policy-dir',type=Path,help='Frozen actor/critic used to score the error sampler')
    main(parser.parse_args())
