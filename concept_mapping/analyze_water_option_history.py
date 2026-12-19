"""Replay the registered SRU water pilot and label water seen before option onset."""
import csv
import json

import jax
import jax.numpy as jnp
import numpy as np
from scipy.ndimage import label as connected_components
import orbax.checkpoint as ocp
from flax import serialization
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import BlockType, DIRECTIONS

from collect_recovery_bank import select
from concept_mapping.sru_water_option import (
    OUT, PARENT, CHECKPOINT, BATCH, HORIZON, key_batch, split_batch, save_csv,
    ActorCriticRNN, initialize_recurrent_carry, logits_for, zero_head, select_policy_actions,
)
from symbolic_map_memory import _visible_indices
from symbolic_motion_inputs import with_motion_inputs


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main():
    dest = OUT/'water_history'
    dest.mkdir(exist_ok=True)
    cfg = json.loads((PARENT/'study_config.json').read_text())
    params = ocp.PyTreeCheckpointer().restore(str(CHECKPOINT))['params']
    head = serialization.from_bytes(zero_head(), (OUT/'water_head.msgpack').read_bytes())
    env = with_motion_inputs(make_craftax_env_from_name(cfg['ENV_NAME'], False), cfg)
    net = ActorCriticRNN(17, cfg)
    reset = jax.vmap(lambda k: env.reset(k, env.default_params))
    step = jax.vmap(lambda k,s,a: env.step(k,s,a,env.default_params))
    def actor(o,h):
        nh, pi, _ = net.apply(params,h,(o[None],jnp.zeros((1,len(o)),bool)))
        return nh, pi.logits[0]

    def record_one(last_water, obs, pos, tick):
        rows, cols = _visible_indices(pos, last_water.shape)
        water = obs[:1323].reshape(7,9,21)[...,BlockType.WATER.value] > .5
        return last_water.at[jnp.where(water,rows,last_water.shape[0]),cols].set(tick,mode='drop')

    @jax.jit
    def history(seeds, cutoff):
        o,s = reset(key_batch(seeds))
        h = initialize_recurrent_carry(len(seeds),cfg)
        hist = jnp.full(s.env_state.map.shape,-1,jnp.int32)
        def advance(c):
            t,(o,s,h),keys,hist,dead = c
            live = t < cutoff
            stamped = jax.vmap(record_one,in_axes=(0,0,0,None))(hist,o,s.env_state.player_position,t)
            ks = split_batch(keys)
            nh,logits = actor(o,h)
            a = select_policy_actions(logits,ks[:,1])
            no,ns,_,done,_ = step(ks[:,2],s,a)
            return (t+1,select(live,(no,ns,nh),(o,s,h)),ks[:,0],
                    select(live,stamped,hist),dead|(live&done))
        _, snap, _, hist, dead = jax.lax.while_loop(lambda c:c[0]<cutoff.max(),advance,
            (jnp.int32(0),(o,s,h),key_batch(seeds^513781),hist,jnp.zeros(len(o),bool)))
        return snap,hist,dead

    @jax.jit
    def first_source(snaps, keys, goal):
        def tick(c,t):
            (o,s,h),keys,ended,source_position,hit_step,died = c
            ks = split_batch(keys)
            nh,base = actor(o,h)
            a = select_policy_actions(logits_for(goal,head,nh,base),ks[:,1])
            no,ns,_,done,_ = step(ks[:,2],s,a)
            drank = ~ended & (ns.env_state.player_drink>s.env_state.player_drink)
            pos = s.env_state.player_position + DIRECTIONS[s.env_state.player_direction]
            dest = ns.env_state
            tile = dest.map[jnp.arange(len(o)),dest.player_position[:,0],dest.player_position[:,1]]
            fatal = done & ((tile==BlockType.LAVA.value)|(dest.player_health<=0))
            return ((no,ns,nh),ks[:,0],ended|drank|done,jnp.where(drank[:,None],pos,source_position),
                    jnp.where(drank,t+1,hit_step),died|(~ended&fatal)),None
        n = len(keys)
        end,_ = jax.lax.scan(tick,(snaps,keys,jnp.zeros(n,bool),jnp.full((n,2),-1),jnp.full(n,-1),
                                  jnp.zeros(n,bool)),jnp.arange(HORIZON))
        return end[-3:]

    starts = read_csv(OUT/'test_starts.csv')
    original = read_csv(OUT/'trials.csv')
    template = (*reset(key_batch(jnp.array([1],jnp.uint32))),initialize_recurrent_carry(1,cfg))
    bank = serialization.from_bytes(template,(OUT/'test_bank.msgpack').read_bytes())
    indices = [k for k,r in enumerate(starts) if r['visible']=='0']
    memories, known_bodies, world_rows = {}, {}, []
    pool = np.random.default_rng(69124783).choice(2**31, 16384, replace=False).astype(np.uint32)[8192:]
    wanted = {int(starts[k]['world']): k for k in indices}
    carry_error = 0.
    for offset in range(0, len(pool), BATCH):
        seeds = pool[offset:offset+BATCH]
        keep = [(i,wanted[int(seed)]) for i,seed in enumerate(seeds) if int(seed) in wanted]
        if not keep:
            continue
        times = np.zeros(BATCH, np.int32)
        for i,k in keep:
            times[i] = int(starts[k]['step'])
        lanes, ix = map(list,zip(*keep))
        snap,hist,dead = jax.device_get(history(seeds,times))
        assert not dead.any()
        for a,b in zip(jax.tree_util.tree_leaves(snap[:2]),jax.tree_util.tree_leaves(bank[:2])):
            np.testing.assert_array_equal(a[lanes],b[ix])
        carry_error = max(carry_error, float(np.abs(snap[2][lanes]-bank[2][ix]).max()))
        # All outcome replays below start with the archived factual carry.
        for i,k in keep:
            row = starts[k]
            last = hist[i]
            pos = snap[1].env_state.player_position[i]
            known = last >= 0
            assert not snap[0][i,:1323].reshape(7,9,21)[...,BlockType.WATER.value].any()
            memories[row['world']] = last
            dist = np.abs(np.argwhere(known) - pos).sum(axis=1)
            current_water = snap[1].env_state.map[i] == BlockType.WATER.value
            components, _ = connected_components(current_water)  # Four-neighbor terrain at option start.
            seen_components = np.unique(components[known & current_water])
            known_bodies[row['world']] = np.isin(components, seen_components) & current_water
            still_dist = np.abs(np.argwhere(known & current_water) - pos).sum(axis=1)
            w = dict(nearest_seen_still_water=int(still_dist.min()) if still_dist.size else None,world=row['world'],start_step=int(row['step']),previous_water_tiles=int(known.sum()),
                     nearest_seen_water=int(dist.min()) if dist.size else None,
                     steps_since_seen=int(times[i]-last.max()) if dist.size else None)
            world_rows.append(w)
    print('Max absolute pre-observation carry discrepancy:',carry_error,flush=True)
    save_csv(dest/'starts.csv',world_rows)
    tested = []
    for offset in range(0,len(original),40):
        # Preserve the exact batch shape and trial keys of the registered evaluation.
        rows = original[offset:offset+40]
        idx = np.arange(offset,offset+40)//4
        keys = jax.vmap(lambda i:jax.random.fold_in(jax.random.PRNGKey(827136),i))(jnp.arange(offset,offset+40))
        batch = jax.tree_util.tree_map(lambda x:x[idx],bank)
        outcomes = [jax.device_get(first_source(batch,keys,g)) for g in (0,1)]
        for lane,row in enumerate(rows):
            assert starts[idx[lane]]['world']==row['world']
            new = dict(row)
            for tag,(positions,times,deaths) in zip(('baseline','water'),outcomes):
                t = int(times[lane])
                assert int(t>0)==int(row[tag+'_drink']) and int(deaths[lane])==int(row[tag+'_death'])
                assert (t if t>0 else HORIZON)==int(row[tag+'_time'])
                if row['visible']=='0':
                    p = tuple(map(int,positions[lane]))
                    new[tag+'_seen_body'] = int(t>0 and known_bodies[row['world']][p])
                    new[tag+'_source'] = ('miss' if t<0 else 'previously_seen' if memories[row['world']][p]>=0 else 'new')
            if row['visible']=='0':
                tested.append(new)
    assert len(tested)==200 and len(memories)==50
    save_csv(dest/'trials.csv',tested)
    summary = []
    rng = np.random.default_rng(144103)
    for radius in (8,6,12):
        for group in ('nearby','farther_only','never_seen','no_nearby'):
            worlds = []
            for row in world_rows:
                d = row['nearest_seen_water']
                name = 'never_seen' if d is None else 'nearby' if d<=radius else 'farther_only'
                if group==name or (group=='no_nearby' and name!='nearby'):
                    worlds.append(row['world'])
            rows = [r for r in tested if r['world'] in worlds]
            stats = dict(radius=radius, group=group,worlds=len(worlds), trials=len(rows))
            for tag in ('baseline','water'):
                stats[tag+'_drinks'] = sum(int(r[tag+'_drink']) for r in rows)
                stats[tag+'_known_body'] = sum(r[tag+'_seen_body'] for r in rows)
                stats[tag+'_known_source'] = sum(r[tag+'_source']=='previously_seen' for r in rows)
            if worlds:
                diffs = [np.mean([int(r['water_drink'])-int(r['baseline_drink']) for r in rows if r['world']==w]) for w in worlds]
                stats['delta_pp'] = 100*np.mean(diffs)
                if len(diffs)>1:
                    draws = rng.choice(diffs,(10000,len(diffs))).mean(1)
                    stats['paired_ci95_pp'] = (np.percentile(draws,[2.5,97.5])*100).tolist()
            summary.append(stats)
    (dest/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))
if __name__=='__main__':
    main()
