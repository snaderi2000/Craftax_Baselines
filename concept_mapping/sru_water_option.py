"""Train and evaluate the forced water option on a frozen regular SRU."""
import csv
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import serialization
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import BlockType, Achievement

from collect_recovery_bank import select
from concept_mapping.sru_plant_goal_pilot import goal_head_optimizer, logits_for, write_json, zero_head
from evaluate_reward_shaped_ppo import select_policy_actions
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from symbolic_motion_inputs import with_motion_inputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'concept_mapping/runs/sru_13b_water_option'
PARENT = ROOT / 'wandb/run-20261124_003315-a9a3b0fa/files'
CHECKPOINT = PARENT / 'policies/13000048640/default'
BATCH = 32
HORIZON = 64
key_batch = jax.vmap(jax.random.PRNGKey)
split_batch = jax.vmap(lambda k: jax.random.split(k, 3))


def visible(obs):
    patch = obs[:, :1323].reshape(-1, 7, 9, 21)
    return (patch[..., BlockType.WATER.value] > .5).any((1, 2))


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    cfg = json.loads((PARENT / 'study_config.json').read_text())
    assert cfg['RECURRENT'] and cfg['SRU_GRU'] and cfg['MOTION_INPUTS']
    params = ocp.PyTreeCheckpointer().restore(str(CHECKPOINT))['params']
    net = ActorCriticRNN(17, cfg)
    env = with_motion_inputs(make_craftax_env_from_name(cfg['ENV_NAME'], False), cfg)
    reset = jax.vmap(lambda k: env.reset(k, env.default_params))
    step = jax.vmap(lambda k, s, a: env.step(k, s, a, env.default_params))

    def actor(obs, carry):
        h, pi, _ = net.apply(params, carry, (obs[None], jnp.zeros((1, len(obs)), bool)))
        return h, pi.logits[0]

    @jax.jit
    def screen(seeds, want_visible):
        obs, state = reset(key_batch(seeds))
        def eligible(o, s):
            return (s.env_state.player_drink <= 2) & ~s.env_state.is_sleeping & (visible(o) == want_visible)
        def active(c):
            (o, s, _), _, done, age = c
            return ~done & ~eligible(o, s) & (age < 1024)
        def advance(c):
            (o, s, h), keys, done, age = c
            live = active(c)
            ks = split_batch(keys)
            nh, logits = actor(o, h)
            a = select_policy_actions(logits, ks[:, 1])
            no, ns, _, nd, _ = step(ks[:, 2], s, a)
            return select(live, (no, ns, nh), (o, s, h)), ks[:, 0], done | (nd & live), age + live
        init = ((obs, state, initialize_recurrent_carry(len(obs), cfg)), key_batch(seeds ^ 513781),
                jnp.zeros(len(obs), bool), jnp.zeros(len(obs), jnp.int32))
        snap, _, done, age = jax.lax.while_loop(lambda c: active(c).any(), advance, init)
        return snap, ~done & eligible(*snap[:2]), age

    worlds = np.random.default_rng(69124783).choice(2**31, 16384, replace=False).astype(np.uint32)
    def bank(part, pool, count):
        path = OUT / f'{part}_bank.msgpack'
        meta = OUT / f'{part}_starts.csv'
        if path.exists():
            template = (*reset(key_batch(jnp.array([1], jnp.uint32))), initialize_recurrent_carry(1, cfg))
            snaps = serialization.from_bytes(template, path.read_bytes())
            with meta.open() as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == len(snaps[0]) == 2*count
            return jax.tree_util.tree_map(jnp.asarray, snaps), rows
        picks, rows, sizes = [], [], [0, 0]
        for offset in range(0, len(pool), BATCH):
            seeds = pool[offset:offset+BATCH]
            # Allocate lanes by visibility before the rollout; stop filling full groups.
            groups = np.arange(BATCH) % 2
            if count in sizes:
                groups[:] = sizes.index(min(sizes))
            snaps, eligible, age = jax.device_get(screen(seeds, groups.astype(bool)))
            for lane in np.flatnonzero(eligible):
                group = int(groups[lane])
                if sizes[group] >= count:
                    continue
                raw = snaps[1].env_state
                picks.append(jax.tree_util.tree_map(lambda x: x[lane], snaps))
                rows.append(dict(world=int(seeds[lane]), visible=group, step=int(age[lane]),
                                 drink=int(raw.player_drink[lane]), prior_drink=int(raw.achievements[lane, Achievement.COLLECT_DRINK.value])))
                sizes[group] += 1
            print(part, offset+BATCH, sizes, flush=True)
            if min(sizes) == count:
                break
        if sizes != [count, count]:
            raise RuntimeError(f'Insufficient {part} starts: {sizes}')
        saved = jax.tree_util.tree_map(lambda *xs: np.stack(xs), *picks)
        np.testing.assert_array_equal(visible(saved[0]), [r['visible'] for r in rows])
        assert np.isfinite(saved[2]).all() and (np.linalg.norm(saved[2],axis=1)>0).all()
        save_csv(meta, rows)
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(serialization.to_bytes(saved))
        tmp.replace(path)
        return jax.tree_util.tree_map(jnp.asarray, saved), rows

    @jax.jit
    def rollout(starts, keys, head, goal):
        def tick(carry, _):
            (obs, s, h), keys, ended = carry
            ks = split_batch(keys)
            features, base = actor(obs, h)
            logits = logits_for(goal, head, features, base)
            a = select_policy_actions(logits, ks[:,1])
            no, ns, _, done, _ = step(ks[:,2], s, a)
            raw = ns.env_state
            active = ~ended
            drank = active & (raw.player_drink > s.env_state.player_drink)
            terminal = done | drank
            tile = raw.map[jnp.arange(len(a)), raw.player_position[:,0], raw.player_position[:,1]]
            died = active & done & ((raw.player_health <= 0) | (tile == BlockType.LAVA.value))
            logp = jnp.take_along_axis(jax.nn.log_softmax(logits), a[:,None], axis=-1)[:,0]
            value = features @ head['value'] + head['offset']
            return ((no, ns, features), ks[:,0], ended | terminal), (features, base, a, logp, value, drank, active, terminal, died)
        return jax.lax.scan(tick, (starts, keys, jnp.zeros(len(keys), bool)), None, length=HORIZON)[1]

    train, tr = bank('train', worlds[:8192], 64)
    test, te = bank('test', worlds[8192:], 50)
    assert {int(r['world']) for r in tr}.isdisjoint(int(r['world']) for r in te)
    head = zero_head()
    features, base = actor(test[0], test[2])
    np.testing.assert_array_equal(logits_for(1, head, features, base), base)
    adam, update = goal_head_optimizer()
    opt = adam.init(head)
    for u in range(16):
        sample_key, play_key, opt_key = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(830092), u), 3)
        ids = jax.random.randint(sample_key, (512,), 0, len(train[0]))
        keys = jax.random.split(play_key, len(ids))
        chunks = []
        for start in range(0, len(ids), 64):
            idx = ids[start:start+64]
            chunks.append(rollout(jax.tree_util.tree_map(lambda x: x[idx], train), keys[start:start+64], head, 1))
        records = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs, axis=1), *chunks)
        head, opt = update(head, opt, records, opt_key)
        assert all(np.isfinite(np.asarray(x)).all() for x in head.values())
        print('update', u+1, 'training drink rate', float(records[5].any(0).mean()), flush=True)
    (OUT / 'water_head.msgpack').write_bytes(serialization.to_bytes(head))
    np.testing.assert_array_equal(logits_for(0, head, features, base), base)

    @jax.jit
    def evaluate(starts, keys, goal):
        _, _, _, _, _, hit, active, _, death = rollout(starts, keys, head, goal)
        return hit.sum(0), death.any(0), active.sum(0)
    trials = []
    ids = np.repeat(np.arange(len(te)), 4)
    for start in range(0, len(ids), 40):
        idx = ids[start:start+40]
        sel = jax.tree_util.tree_map(lambda x: x[idx], test)
        keys = jax.vmap(lambda i: jax.random.fold_in(jax.random.PRNGKey(827136), i))(jnp.arange(start,start+len(idx)))
        both = [jax.device_get(evaluate(sel, keys, g)) for g in (0, 1)]
        for lane, i in enumerate(idx):
            row = dict(world=int(te[i]['world']), visible=int(te[i]['visible']), repeat=(start+lane)%4)
            for label, (hits, deaths, steps) in zip(('baseline','water'), both):
                assert hits[lane] <= 1
                row.update({label+'_drink':int(hits[lane]),label+'_death':int(deaths[lane]),
                            label+'_time':int(steps[lane]) if hits[lane] else HORIZON})
            trials.append(row)
    save_csv(OUT/'trials.csv', trials)
    rng = np.random.default_rng(617142)
    group_stats, draws = {}, []
    for label, v in [('out_of_view', 0), ('visible', 1), ('balanced', None)]:
        rows = [r for r in trials if v is None or r['visible'] == v]
        paired = np.array([r['water_drink']-r['baseline_drink'] for r in rows]).reshape(-1, 4).mean(1)
        if v is not None:
            boot = rng.choice(paired, (10000,len(paired)), replace=True).mean(1)
            draws.append(boot)
        else:
            boot = np.mean(draws, axis=0)
        group_stats[label] = dict(trials=len(rows), worlds=len(paired),
            **{k:sum(r[k] for r in rows) for k in ('baseline_drink','water_drink','baseline_death','water_death')},
            **{k:np.mean([r[k] for r in rows]) for k in ('baseline_time','water_time')},
            difference_pp=100*paired.mean(), paired_ci95_pp=(100*np.percentile(boot,[2.5,97.5])).tolist())
    report = dict(checkpoint=str(CHECKPOINT), training_worlds=len(tr), training_slots=16*512*64, test_worlds=len(te),
                  temperature=1.0, horizon=64, results=group_stats)
    write_json(OUT/'results.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
