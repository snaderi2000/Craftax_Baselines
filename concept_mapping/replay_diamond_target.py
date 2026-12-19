"""Trace diamond visibility, orientation, and mining in the world 845 repeat audit."""
import argparse
import csv
from collections import deque
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from craftax.craftax_classic.constants import Achievement, Action, BlockType, DIRECTIONS, SOLID_BLOCKS
from craftax.craftax_env import make_craftax_env_from_name

from audit_death4_repeats import (BATCH, REPEATS, RUN, SEED, ActorCriticRNN,
    initialize_recurrent_carry, panel, select_policy_actions, simulator_state,
    with_map_memory, with_motion_inputs)

WORLD = 845
OUT = RUN / 'repeat_audit' / 'targeted_replays' / 'world845'
HORIZON = 10_000


def load_policy():
    _, report = panel('death4')
    cfg = json.loads((RUN / 'death4/gru/inference_config.json').read_text())
    path = Path(report['checkpoint'])
    if (path / 'default').is_dir():
        path = path / 'default'
    loader = ocp.PyTreeCheckpointer()
    shard = jax.sharding.SingleDeviceSharding(jax.local_devices()[0])
    opts = jax.tree_util.tree_map(lambda _: ocp.ArrayRestoreArgs(sharding=shard), loader.metadata(str(path)))
    return cfg, loader.restore(str(path), restore_args=opts)['params']


def sight_route(terrain):
    # Full reset terrain is privileged. The guide stops just inside the crop.
    # It issues movement only, without interacting, turning toward the ore, or mining.
    ore = np.argwhere(terrain == BlockType.DIAMOND.value)
    assert ore.shape == (1, 2)
    blocked = {int(x) for x in SOLID_BLOCKS} | {BlockType.LAVA.value, BlockType.OUT_OF_BOUNDS.value, BlockType.INVALID.value}
    passable = ~np.isin(terrain, list(blocked))
    y, x = np.indices(terrain.shape)
    in_view = (np.abs(y-ore[0,0]) <= 3) & (np.abs(x-ore[0,1]) <= 4)
    distance = np.full(terrain.shape, 999, np.int32)
    route = np.zeros(terrain.shape, np.int32)
    frontier = deque(map(tuple, np.argwhere(in_view & passable)))
    distance[in_view & passable] = 0
    while frontier:
        y, x = frontier.popleft()
        for dy, dx, action in ((1,0,Action.UP),(-1,0,Action.DOWN),(0,1,Action.LEFT),(0,-1,Action.RIGHT)):
            ny, nx = y+dy, x+dx
            if (0<=ny<terrain.shape[0] and 0<=nx<terrain.shape[1] and passable[ny,nx]
                    and distance[ny,nx] == 999):
                distance[ny,nx] = distance[y,x]+1
                route[ny,nx] = action.value
                frontier.append((ny,nx))
    return jnp.asarray(distance), jnp.asarray(route)


def trace(cfg, weights, guide=None):
    base = make_craftax_env_from_name(cfg['ENV_NAME'], auto_reset=False)
    env = with_motion_inputs(with_map_memory(base, cfg), cfg)
    params = env.default_params
    net = ActorCriticRNN(17, cfg)

    @jax.jit
    def rollout(repeats):
        reset_key, source = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED), WORLD))
        reset_keys = jnp.broadcast_to(reset_key, (BATCH, 2))
        streams = jnp.where(repeats[:, None] == 0, source, jax.vmap(jax.random.fold_in, in_axes=(None, 0))(source, repeats))
        obs, state = jax.vmap(env.reset, in_axes=(0, None))(reset_keys, params)
        terrain = simulator_state(state).map[0]
        where = jnp.argwhere(terrain == BlockType.DIAMOND.value, size=1)[0]
        carry = (obs, state, streams, initialize_recurrent_carry(BATCH, cfg), jnp.zeros(BATCH, bool),
                 jnp.zeros(BATCH, jnp.int32), jnp.zeros(BATCH), simulator_state(state).achievements,
                 jnp.zeros(BATCH, bool), jnp.zeros(BATCH, bool), jnp.zeros(BATCH, jnp.int32))

        def step(c, _):
            obs, state, keys, hidden, done, lengths, returns, achievements, seen, started, overrides = c
            splits = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            hidden, pi, _ = net.apply(weights, hidden, (obs[None], done[None]))
            act = select_policy_actions(pi.logits[0], splits[:,1], temperature=1.)
            raw = simulator_state(state)
            visible = (obs[:, :1323].reshape((BATCH,7,9,21))[:,:,:,BlockType.DIAMOND.value] > 0).any(axis=(1,2))
            seen = seen | visible
            forced = jnp.zeros(BATCH,bool)
            if guide is not None:
                distance, route = guide
                y, x = raw.player_position.T
                d = distance[y,x]
                # One attempt, triggered at first static-path distance within 12 from visibility.
                # Bound even a dynamically blocked route to 24 decisions.
                started |= (~done & ~seen & (raw.inventory.iron_pickaxe>0) & (d>0) & (d<=12))
                forced = (~done & started & ~seen & (overrides<24) & (route[y,x]!=0))
                act = jnp.where(forced, route[y,x], act)
                overrides += forced
            facing = jnp.all(raw.player_position + DIRECTIONS[raw.player_direction] == where, axis=1)
            obs, next_state, reward, terminal, _ = jax.vmap(env.step, in_axes=(0,0,0,None))(splits[:,2],state,act,params)
            after = simulator_state(next_state)
            new_carry = (obs, next_state, splits[:,0], hidden, done | terminal, lengths + ~done,
                         returns + (~done)*reward, jnp.where(done[:,None],achievements,after.achievements), seen, started, overrides)
            fields = (raw.player_position.astype(jnp.int8), visible, raw.inventory.iron_pickaxe > 0,
                      facing, act.astype(jnp.int8), raw.is_sleeping,
                      after.achievements[:,Achievement.COLLECT_DIAMOND.value], after.achievements[:,Achievement.COLLECT_DRINK.value], forced)
            return new_carry, fields

        final, frames = jax.lax.scan(step, carry, xs=None, length=HORIZON)
        return terrain, where, final[5:8], frames
    return rollout


def time_first(mask):
    times = np.flatnonzero(mask)
    return int(times[0]) if len(times) else -1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--guide-to-sight', action='store_true', help='Run the one-shot diagnostic route into sight using the saved reset map.')
    args = parser.parse_args()
    cfg, weights = load_policy()
    guide = sight_route(np.load(OUT/'baseline_trace.npz')['terrain']) if args.guide_to_sight else None
    run = trace(cfg, weights, guide)
    repeats = np.minimum(np.arange(BATCH), REPEATS)
    terrain, ore, (lengths, returns, ach), frames = jax.device_get(run(jnp.array(repeats)))
    assert np.count_nonzero(terrain==BlockType.DIAMOND.value) == 1
    lanes = REPEATS+1
    fields = ['positions','crop_visible','pick','facing','action','sleeping','has_diamond_after','has_drink_after','guide_active']
    trace_data = {k: v[:, :lanes].swapaxes(0,1) for k,v in zip(fields,frames)}
    OUT.mkdir(parents=True,exist_ok=True)
    archive = {}
    for p in sorted((RUN/'repeat_audit').glob('death4-shard[0-9].csv')):
        with p.open() as f:
            archive.update({int(r['repeat']):r for r in csv.DictReader(f) if int(r['world_id'])==WORLD})
    rows = []
    for i in range(lanes):
        n = int(lengths[i])
        pos, visible, pick, facing, act, asleep, diamond, drink, assisted = [trace_data[k][i,:n] for k in fields]
        step = np.arange(n)
        mine = time_first(diamond)
        got = mine+1 if mine>=0 else -1
        first_drink = time_first(drink)
        missing = ';'.join(a.name.lower() for a in Achievement if not ach[i,a.value])
        original = archive[i]
        assert np.any(assisted) or (int(original['length'])==n and int(original['first_diamond_step'])==got
                and int(original['first_drink_step'])==(first_drink+1 if first_drink>=0 else -1)
                and missing==original['missing'] and abs(float(returns[i])-float(original['original_return']))<1e-4), i
        seeking = ~np.r_[False,diamond[:-1]]
        delta = np.abs(pos.astype(int) - ore)
        dist = delta.sum(axis=1)
        assert np.array_equal(visible, (delta[:,0]<=3) & (delta[:,1]<=4) & seeking), i
        equipped = seeking & pick
        first_sight = time_first(visible)
        post_pick = time_first(pick)
        first_post = time_first(visible & equipped)
        exposed_periods = visible & ~np.r_[False,visible[:-1]]
        adjacent = dist==1
        eligible = equipped & facing
        harvest_attempt = eligible & ~asleep & (act==Action.DO.value)
        rows.append(dict(repeat=i,world=WORLD,win=int(not missing),length=n,first_pick_obs=post_pick,
                         first_diamond_obs=first_sight,first_post_pick_sight_obs=first_post,
                         first_post_pick_reentry_obs=time_first(exposed_periods & equipped & (step>first_sight)),
                         first_adjacent_post_pick_obs=time_first(adjacent & equipped),
                         first_facing_post_pick_obs=time_first(eligible),first_facing_DO_obs=time_first(harvest_attempt),
                         collect_step=got,visible_before_pick=int((visible & ~pick).sum()),
                         visible_post_pick_before_collection=int((visible & equipped).sum()),
                         sight_intervals_before_collection=int(exposed_periods.sum()),
                         adjacent_equipped_obs=int((equipped & adjacent).sum()),facing_equipped_obs=int(eligible.sum()),
                         facing_awake_DO_count=int(harvest_attempt.sum()),min_post_pick_manhattan=int(dist[equipped].min()),
                         closest_post_pick_row_gap=int(delta[time_first(equipped & (dist==dist[equipped].min())),0]),
                         closest_post_pick_col_gap=int(delta[time_first(equipped & (dist==dist[equipped].min())),1]),
                         distinct_tiles_before_mining=int(len(np.unique(pos[seeking],axis=0))),
                         first_drink_step=first_drink+1 if first_drink>=0 else -1,guide_decisions=int(assisted.sum()),
                         first_guide_obs=time_first(assisted),missing=missing))
    with (OUT/('guide_episodes.csv' if args.guide_to_sight else 'episodes.csv')).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    np.savez_compressed(OUT/('guide_trace.npz' if args.guide_to_sight else 'baseline_trace.npz'), terrain=terrain,diamond_yx=ore,lengths=lengths[:lanes],**trace_data)
    print(json.dumps({'traces':len(rows),'guide_to_sight':args.guide_to_sight,
                      'diamond_yx':ore.tolist(),'rows':rows}))


if __name__=='__main__':
    main()
