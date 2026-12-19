"""Pair the unmodified 20.15B death4 policy with observed-water returns on world 275."""
import csv
import json
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from craftax.craftax_classic.constants import Achievement, Action
from craftax.craftax_env import make_craftax_env_from_name

from audit_death4_repeats import (
    BATCH, RUN, SEED, ActorCriticRNN, death_diagnostic, initialize_recurrent_carry,
    panel, record, select_policy_actions, simulator_state, with_map_memory, with_motion_inputs,
)
from symbolic_water_trail import ObservedWaterTrailWrapper, WATER_TRAIL_FEATURES

WORLD = 275
ARMS = ('policy', 'once_2', 'repeat_2', 'repeat_4')
OUT = RUN / 'repeat_audit/targeted_replays/world275'


def evaluator(cfg, weights):
    rawenv = make_craftax_env_from_name(cfg['ENV_NAME'], auto_reset=False)
    # The wrapper records only visible terrain. Strip its side channel before
    # every net.apply so all four arms see the checkpoint's exact observation.
    env = ObservedWaterTrailWrapper(with_motion_inputs(with_map_memory(rawenv, cfg), cfg))
    net = ActorCriticRNN(17, cfg)
    p = env.default_params
    events = jnp.array([Achievement.COLLECT_DRINK.value, Achievement.COLLECT_DIAMOND.value])
    arm = jnp.repeat(jnp.arange(4), 16)
    threshold = jnp.where(arm == 3, 4, 2)
    directions = jnp.array([Action.UP.value, Action.DOWN.value, Action.LEFT.value, Action.RIGHT.value])
    offsets = (0, 8, 16, 32, 48)

    @jax.jit
    def run(repeats):
        split = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED), WORLD), 2)
        resets = jnp.tile(split[0][None], (BATCH, 1))
        keys = jax.vmap(lambda r: jax.random.fold_in(split[1], r))(repeats)
        obs, states = jax.vmap(env.reset, in_axes=(0, None))(resets, p)
        raw = simulator_state(states)
        z = jnp.zeros(BATCH, jnp.int32)
        meta = dict(duration=z, cooldown=z, starts=z, successes=z, guided=z, changed=z,
                    first_trigger=z-1, first_sip=z-1, thirst_zero=z, first_complete=z-1)
        snapshots = jnp.full((BATCH, len(offsets), 5), -1, jnp.int32)
        initial = (0, obs, states, keys, jnp.zeros(BATCH, bool),
                   initialize_recurrent_carry(BATCH, cfg), z, jnp.zeros(BATCH), raw, keys,
                   z, raw.achievements, jnp.full((BATCH, 2), -1, jnp.int32), z, meta, snapshots)

        def step(c):
            t, obs, states, keys, done, hidden, length, ret, prev, last_key, last_act, ach, first, hp, m, snapshots = c
            sk = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            hidden, pi, _ = net.apply(weights, hidden, (obs[None, :, :-WATER_TRAIL_FEATURES], done[None]))
            suggested = select_policy_actions(pi.logits[0], sk[:, 1], temperature=1.)
            before = simulator_state(states)
            cardinal = obs[:, -6:-2] > 0.5
            reachable = cardinal.any(1)
            distance = jnp.where(obs[:, -2] > .5,
                                 states.water_dist[jnp.arange(BATCH), before.player_position[:,0], before.player_position[:,1]], 255)
            # The checkpoint's proposed move breaks ties between downhill neighbors.
            # At a bank already facing water, DO takes precedence over turning.
            towards = (cardinal * (1 + (directions[None] == suggested[:, None]))).argmax(1)
            facing_water = (distance == 1) & ((directions[None] == before.player_direction[:, None]) & cardinal).any(1)
            command = jnp.where(facing_water, Action.DO.value, directions[towards])
            unfinished = ~done & ~before.achievements.all(1)
            eligible = unfinished & reachable & ~before.is_sleeping
            trigger = eligible & (before.player_drink <= threshold) & (m['duration'] == 0) & (m['cooldown'] == 0)
            start = trigger & (arm > 0) & ((arm != 1) | (m['starts'] == 0))
            guided = eligible & ((m['duration'] > 0) | start)
            action = jnp.where(guided, command, suggested)
            obs, states, reward, end, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(sk[:, 2], states, action, p)
            after = simulator_state(states)
            # While guiding we are below full hydration. Every successful sip
            # increases the meter, even on a turn it otherwise would have fallen.
            sip = (~done) & (after.player_drink > before.player_drink)
            duration = m['duration'] + guided.astype(jnp.int32)
            stop = (start | (m['duration'] > 0)) & (sip | (duration >= 48) | ~eligible | end)
            first_trigger = jnp.where(trigger & (m['first_trigger'] < 0), t, m['first_trigger'])
            record_sip = sip & (first_trigger >= 0) & (m['first_sip'] < 0)
            meta = dict(duration=jnp.where(stop, 0, duration),
                        cooldown=jnp.where(stop, 12, jnp.maximum(m['cooldown']-1, 0)),
                        starts=m['starts']+start, successes=m['successes']+(guided & sip),
                        guided=m['guided']+guided, changed=m['changed']+(guided & (command != suggested)),
                        first_trigger=first_trigger, first_sip=jnp.where(record_sip,t+1,m['first_sip']),
                        thirst_zero=m['thirst_zero']+(unfinished & (before.player_drink==0)),
                        first_complete=jnp.where((~done) & after.achievements.all(1) & (m['first_complete']<0),t+1,m['first_complete']))
            values = jnp.column_stack((before.player_position,before.player_drink,distance,before.player_health))
            for i, offset in enumerate(offsets):
                take=(~done) & (first_trigger>=0) & (t==first_trigger+offset)
                snapshots=snapshots.at[:,i,:].set(jnp.where(take[:,None],values,snapshots[:,i,:]))
            terminal = end & ~done
            def keep(new, old):
                return jnp.where(terminal.reshape((BATCH,) + (1,) * (new.ndim - 1)), new, old)
            first = jnp.where((~done[:, None]) & (first < 0) & after.achievements[:,events],t+1,first)
            return (t+1,obs,states,sk[:,0],done|end,hidden,length+(~done),ret+(~done)*reward,
                    jax.tree_util.tree_map(keep,before,prev),keep(sk[:,2],last_key),keep(action,last_act),
                    keep(after.achievements,ach),first,keep(after.player_health,hp),meta,snapshots)

        r = jax.lax.while_loop(lambda c: (c[0]<10000) & ~c[4].all(),step,initial)
        d=jax.vmap(death_diagnostic,in_axes=(0,0,0,None,None))(r[8],r[10],r[9],rawenv.static_env_params,p)
        return (r[4],r[6],r[7],r[11],r[12],r[13],d),r[14],r[15]
    return run


def write_csv(path, rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    _,summary=panel('death4')
    cfg=json.loads((RUN/'death4/gru/inference_config.json').read_text())
    ckpt=ocp.PyTreeCheckpointer()
    path=Path(summary['checkpoint'])
    path=str(path/'default' if (path/'default').is_dir() else path)
    sharding=jax.sharding.SingleDeviceSharding(jax.local_devices()[0])
    args=jax.tree_util.tree_map(lambda _:ocp.ArrayRestoreArgs(sharding=sharding),ckpt.metadata(path))
    evaluate=evaluator(cfg,ckpt.restore(path,restore_args=args)['params'])
    archived={}
    for file in (RUN/'repeat_audit').glob('death4-shard[0-9].csv'):
        with file.open() as f:
            archived.update({int(r['repeat']):r for r in csv.DictReader(f) if int(r['world_id'])==WORLD})
    assert set(archived)==set(range(17))
    rows=[];traces=[]
    for start in range(1,81,16):
        repeats=np.tile(np.arange(start,start+16),4)
        arrays,meta,snaps=jax.device_get(evaluate(jnp.asarray(repeats)))
        for lane,rep in enumerate(repeats.tolist()):
            arm=ARMS[lane//16]
            row=record('death4',WORLD,rep,True,None,arrays,lane)
            if arm=='policy' and rep<=16:
                for k in ['length','all_22','missing','cause','sleep_hit','first_drink_step','first_diamond_step','timeout','drink']:
                    assert str(row[k])==archived[rep][k],(rep,k,row[k],archived[rep][k])
                assert abs(row['original_return']-float(archived[rep]['original_return']))<1e-4
            row['arm']=arm
            row.update({k:int(v[lane]) for k,v in meta.items() if k not in ('cooldown','duration')})
            rows.append(row)
            for i,offset in enumerate([0,8,16,32,48]):
                y,x,drink,distance,hp=map(int,snaps[lane,i])
                if y>=0:traces.append(dict(repeat=rep,arm=arm,step=row['first_trigger']+offset,
                                           offset=offset,row=y,col=x,drink=drink,route_distance=distance,health=hp))
        write_csv(OUT/'episodes.csv',rows);write_csv(OUT/'first_return_trace.csv',traces)
        print(f'Finished repeats {start} to {start+15}',flush=True)
    results={}
    for group,lo,hi in [('audited',1,16),('fresh',17,80)]:
        selected={(r['arm'],r['repeat']):r for r in rows if lo<=r['repeat']<=hi}; results[group]={}
        for arm in ARMS:
            rs=[selected[arm,i] for i in range(lo,hi+1)]
            base=[selected['policy',i] for i in range(lo,hi+1)]
            results[group][arm]=dict(wins=sum(r['all_22'] for r in rs),n=len(rs),
                rescued=[r['repeat'] for r,b in zip(rs,base) if r['all_22'] and not b['all_22']],
                lost=[r['repeat'] for r,b in zip(rs,base) if b['all_22'] and not r['all_22']],
                prewin_causes=dict(Counter(r['cause'] for r in rs if not r['all_22'])),
                starts=sum(r['starts'] for r in rs),guided_sips=sum(r['successes'] for r in rs),
                changed_actions=sum(r['changed'] for r in rs),empty_drink_steps_before_win_or_terminal=sum(r['thirst_zero'] for r in rs))
    (OUT/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results),flush=True)


if __name__=='__main__':
    main()
