"""Replay the 20.15B T=1 failures and sampled wins on their exact original resets."""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from craftax.craftax_classic import game_logic as game
from craftax.craftax_classic.constants import Achievement, Action, BlockType
from craftax.craftax_env import make_craftax_env_from_name

RUN = Path(__file__).resolve().parent / 'runs' / 'v3_trail_19p15b_death2_vs_death4_1b'
sys.path.insert(0, str(RUN / 'src'))
from evaluate_reward_shaped_ppo import select_policy_actions
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from symbolic_map_memory import simulator_state, with_map_memory
from symbolic_motion_inputs import with_motion_inputs

SEED = 29112691
CONTROL_SAMPLE_SEED = 20261129
BATCH = 64
REPEATS = 16


def panel(arm):
    folder = RUN / arm / 'gru' / 'evaluation_wallclock_t1p0'
    summary = json.loads((folder / 'summary.json').read_text())
    assert summary['temperature'] == 1 and summary['evaluation_seed'] == SEED
    assert summary['world_seeds_file'] is None and summary['training_steps'] == 20150222848
    with (folder / 'episodes.csv').open() as f:
        rows = {int(r['episode']): r for r in csv.DictReader(f)}
    assert len(rows) == 1024
    return rows, summary


def death_diagnostic(state, action, key, static, params):
    # Re-evaluate only the final transition to locate the health change at the
    # mob and intrinsic stages. Spawn and plant updates cannot alter these vitals.
    effective = jnp.where(state.is_sleeping, Action.NOOP.value, action)
    key, act_key = jax.random.split(key)
    before = game.do_action(act_key, game.do_crafting(state, effective), effective, static)
    before = game.move_player(game.place_block(before, effective, static), effective)
    _, mob_key = jax.random.split(key)
    after = game.update_mobs(mob_key, before, params, static)
    hits = (before.zombies.mask & (after.zombies.attack_cooldown == 5)).sum()
    zombie = 2 * hits + 5 * ((hits > 0) & before.is_sleeping)
    arrow = before.player_health - after.player_health - zombie
    final = game.update_player_intrinsics(after, effective)
    drain = after.player_health - final.player_health
    delta = jnp.indices(before.map.shape) - before.player_position[:, None, None]
    dist = jnp.abs(delta).sum(0)
    water = jnp.where(before.map == BlockType.WATER.value, dist, 999).min()
    tile = before.map[before.player_position[0], before.player_position[1]]
    return jnp.array([zombie, arrow, drain, final.player_food, final.player_drink,
                      final.player_energy, final.is_sleeping, before.is_sleeping,
                      tile == BlockType.LAVA.value, water, game.update_health(final).player_health],
                     dtype=jnp.int32)


def build_rollout(cfg, weights):
    rawenv = make_craftax_env_from_name(cfg['ENV_NAME'], auto_reset=False)
    env = with_motion_inputs(with_map_memory(rawenv, cfg), cfg)
    net = ActorCriticRNN(17, cfg)
    p = env.default_params
    first_events = jnp.array([Achievement.COLLECT_DRINK.value, Achievement.COLLECT_DIAMOND.value])

    @jax.jit
    def run(ids, repeats):
        split = jax.vmap(lambda i: jax.random.split(jax.random.fold_in(jax.random.PRNGKey(SEED), i), 2))(ids)
        # Keep the entire reset unchanged, including the simulator's initial state RNG.
        # Repeat 0 reproduces the parent stream. Other runs share their fresh
        # per-world stream across policies but have distinct action/dynamics subkeys.
        keys = jnp.where(repeats[:, None] == 0, split[:, 1],
                         jax.vmap(jax.random.fold_in)(split[:, 1], repeats))
        obs, states = jax.vmap(env.reset, in_axes=(0, None))(split[:, 0], p)
        raw = simulator_state(states)
        ints = jnp.zeros(BATCH, jnp.int32)
        initial = (0, obs, states, keys, jnp.zeros(BATCH, bool),
                   initialize_recurrent_carry(BATCH, cfg), ints, jnp.zeros(BATCH),
                   raw, keys, ints, raw.achievements, -jnp.ones((BATCH, 2), jnp.int32), ints)

        def step(c):
            t, obs, states, keys, done, h, length, ret, prev, last_key, last_act, ach, first, hp = c
            sk = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            h, pi, _ = net.apply(weights, h, (obs[None], done[None]))
            action = select_policy_actions(pi.logits[0], sk[:, 1], temperature=1.)
            obs, next_states, reward, end, _ = jax.vmap(env.step, in_axes=(0, 0, 0, None))(
                sk[:, 2], states, action, p)
            terminal = end & ~done
            def keep(new, old):
                return jnp.where(terminal.reshape((BATCH,) + (1,) * (new.ndim-1)), new, old)
            prev = jax.tree_util.tree_map(keep, simulator_state(states), prev)
            after = simulator_state(next_states)
            first = jnp.where((~done[:, None]) & (first < 0) & after.achievements[:, first_events], t+1, first)
            return (t+1, obs, next_states, sk[:, 0], done | end, h, length+(~done),
                    ret+(~done)*reward, prev, keep(sk[:, 2], last_key), keep(action, last_act),
                    keep(after.achievements, ach), first, keep(after.player_health, hp))

        result = jax.lax.while_loop(lambda c: (c[0] < 10000) & ~c[4].all(), step, initial)
        diag = jax.vmap(death_diagnostic, in_axes=(0, 0, 0, None, None))(
            result[8], result[10], result[9], rawenv.static_env_params, p)
        return result[4], result[6], result[7], result[11], result[12], result[13], diag
    return run


def record(policy, world, repeat, miss, original, arrays, lane):
    done, length, returns, achievements, first, health, diag = (a[lane] for a in arrays)
    zombie, arrow, drain, food, drink, energy, sleeping, was_asleep, lava, water, checked_hp = map(int, diag)
    assert done and checked_hp == health and zombie >= 0 and arrow >= 0, (world, repeat, diag, health)
    dead = bool(lava or health <= 0)
    missing = ';'.join(a.name.lower() for a in Achievement if not achievements[a.value])
    combat = zombie + arrow > 0
    vitals = [k for k, v in [('thirst', drink == 0), ('hunger', food == 0),
                              ('exhaustion', energy == 0 and not sleeping)] if v]
    if lava:
        source = 'lava'
    elif not dead:
        source = 'time_limit'
    elif combat and drain > 0:
        source = 'mob_and_deprivation'
    elif combat:
        source = 'zombie_and_arrow' if zombie and arrow else 'zombie' if zombie else 'arrow'
    elif drain > 0:
        source = 'deprivation'
    else:
        source = 'unclassified'
    cause = source
    if combat and vitals and dead and not lava:
        cause = 'mob_with_depleted_vitals'
    elif source == 'deprivation':
        cause = '_and_'.join(vitals) if vitals else 'deprivation'
    row = dict(policy=policy, world_id=world, cohort='miss' if miss else 'win', repeat=repeat,
               all_22=int(not missing), length=int(length), timeout=int(not dead), lava=lava,
               missing=missing, food=food, drink=drink, energy=energy, sleeping=sleeping,
               sleep_hit=int(bool(was_asleep and combat)), damage_source=source, cause=cause,
               original_return=float(returns), first_drink_step=int(first[0]),
               first_diamond_step=int(first[1]), terminal_water_manhattan=water,
               zombie_damage=zombie, arrow_damage=arrow, intrinsic_damage=drain)
    if repeat == 0:
        match = (
            int(length) == int(original['length']) and
            abs(float(returns) - float(original['original_return'])) < 1e-4 and
            bool(dead) == (original['timeout'] == 'False') and bool(lava) == (original['lava'] == 'True') and
            all(bool(achievements[a.value]) == bool(int(original[a.name.lower()])) for a in Achievement) and
            all(int(f) == int(original[k] or -1) for f, k in zip(first, ['first_drink_step','first_diamond_step'])))
        if not match:
            raise RuntimeError(f'Original trajectory mismatch for {policy} world {world}: {row} vs {original}')
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--policy', required=True, choices=['death4', 'death2'])
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    if not 0 <= args.shard < args.shards <= 78:
        p.error('Invalid shard number/count')
    death4, _ = panel('death4')
    misses = {w for w,r in death4.items() if r['all_22'] == 'False'}
    assert len(misses) == 39
    controls = random.Random(CONTROL_SAMPLE_SEED).sample(sorted(death4.keys() - misses), 39)
    worlds = sorted(misses.union(controls))[args.shard::args.shards]
    original, summary = panel(args.policy)
    cfg = json.loads((RUN / args.policy / 'gru' / 'inference_config.json').read_text())
    ckpt = ocp.PyTreeCheckpointer()
    path = Path(summary['checkpoint'])
    path = str(path/'default' if (path/'default').is_dir() else path)
    sharding = jax.sharding.SingleDeviceSharding(jax.local_devices()[0])
    restore = jax.tree_util.tree_map(lambda _: ocp.ArrayRestoreArgs(sharding=sharding), ckpt.metadata(path))
    run = build_rollout(cfg, ckpt.restore(path, restore_args=restore)['params'])

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f'{args.policy}-shard{args.shard}.csv'
    temp = path.with_suffix('.partial.csv')
    schedule = [(world, rep) for rep in range(1, REPEATS+1) for world in worlds]
    batches = [[(w,0) for w in worlds[s:s+BATCH]] for s in range(0,len(worlds),BATCH)]
    batches.extend(schedule[s:s+BATCH] for s in range(0,len(schedule),BATCH))
    with temp.open('w') as f:
        writer = None
        for index, items in enumerate(batches):
            padded = items + [items[-1]] * (BATCH-len(items))
            ids, repeats = zip(*padded)
            arrays = jax.device_get(run(jnp.array(ids), jnp.array(repeats)))
            rows = [record(args.policy, w, r, w in misses, original[w], arrays, i)
                    for i, (w,r) in enumerate(items)]
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            print(f'{args.policy} shard {args.shard}: finished batch {index+1}/{len(batches)} '
                  f'({len(items)} trials)', flush=True)
    temp.replace(path)


if __name__ == '__main__':
    main()
