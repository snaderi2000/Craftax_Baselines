"""Measure the consequences of issuing a learned command in matched natural states."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

N_CODES = 16
PARENT = N_CODES
# Every metric is an event in the branch and uses the same rate units.
EVENTS = (
    'raised drink meter', 'raised food meter', 'lost health', 'entered sleep',
    'gained wood', 'gained stone', 'gained coal', 'gained iron', 'gained diamond',
    'gained a pickaxe', 'gained a sword', 'earned an achievement', 'first planted',
    'first ate a plant', 'newly saw diamond', 'newly saw ripe crop', 'newly saw water',
    'reached five tiles from start', 'reached four tiles north', 'reached four tiles south',
    'reached four tiles west', 'reached four tiles east', 'episode ended',
)


def make_simulation(trail, worker_residual, encode_trajectory_jax, horizon):
    import jax
    import jax.numpy as jnp
    from craftax.craftax_classic.constants import Achievement, BlockType
    from symbolic_map_memory import simulator_state

    env = trail.env
    reset_env = jax.vmap(env.reset, in_axes=(0, None))
    step_env = jax.vmap(env.step, in_axes=(0, 0, 0, None))
    key_array = jax.vmap(jax.random.PRNGKey)

    def select(mask, a, b):
        def leaf(x, y):
            return jnp.where(mask.reshape(mask.shape + (1,) * (x.ndim - 1)), x, y)
        return jax.tree_util.tree_map(leaf, a, b)

    def step_keys(seeds, ticks, stream):
        # Branches deliberately share action and simulator randomness at each tick.
        return jax.vmap(lambda s, t: jax.random.fold_in(
            jax.random.fold_in(jax.random.PRNGKey(s), stream), t))(seeds, ticks)

    def reset(seeds):
        obs, state = reset_env(key_array(seeds), env.default_params)
        return obs, state, trail.zero_hidden(len(seeds)), jnp.zeros(len(seeds), bool)

    def advance(frame, seeds, hidden, logits):
        obs, state, _, done = frame
        ticks = simulator_state(state).timestep
        actions = jax.vmap(jax.random.categorical)(step_keys(seeds, ticks, 3141), logits)
        next_obs, next_state, _, ended, _ = step_env(
            step_keys(seeds, ticks, 2718), state, actions, env.default_params)
        new_frame = select(~done, (next_obs, next_state, hidden, ended), frame)
        return new_frame, jnp.where(done, 0, actions)

    def prefix(weights, frame, seeds, steps):
        def tick(i, frame):
            obs, _, hidden, done = frame
            hidden, logits, _ = trail.policy(weights, obs, hidden, done)
            return advance(frame, seeds, hidden, logits)[0]
        return jax.lax.fori_loop(0, steps, tick, frame)

    def visibility(obs):
        tiles = obs[:, :7*9*21].reshape(-1, 7, 9, 21).any(axis=(1, 2))
        return tiles[:, jnp.array([BlockType.DIAMOND.value, BlockType.RIPE_PLANT.value,
                                   BlockType.WATER.value])]

    def events(current, after, anchor_position, anchor_visibility, next_obs, ended):
        before, inv = current.inventory, after.inventory
        pick = ((inv.wood_pickaxe > before.wood_pickaxe) | (inv.stone_pickaxe > before.stone_pickaxe)
                | (inv.iron_pickaxe > before.iron_pickaxe))
        sword = ((inv.wood_sword > before.wood_sword) | (inv.stone_sword > before.stone_sword)
                 | (inv.iron_sword > before.iron_sword))
        achieved = after.achievements.astype(bool) & ~current.achievements.astype(bool)
        delta = after.player_position - anchor_position
        sight = visibility(next_obs) & ~anchor_visibility & ~ended[:, None]
        return jnp.stack((
            after.player_drink > current.player_drink, after.player_food > current.player_food,
            after.player_health < current.player_health, after.is_sleeping & ~current.is_sleeping,
            inv.wood > before.wood, inv.stone > before.stone, inv.coal > before.coal,
            inv.iron > before.iron, inv.diamond > before.diamond, pick, sword, achieved.any(-1),
            achieved[:, Achievement.PLACE_PLANT.value], achieved[:, Achievement.EAT_PLANT.value],
            sight[:, 0], sight[:, 1], sight[:, 2], jnp.abs(delta).sum(-1) >= 5,
            delta[:, 0] <= -4, delta[:, 0] >= 4, delta[:, 1] <= -4, delta[:, 1] >= 4, ended,
        ), axis=-1)

    def branches(weights, worker, encoder, frame, seeds):
        group = N_CODES + 1
        batch = len(seeds)
        frame = jax.tree_util.tree_map(lambda x: jnp.repeat(x, group, axis=0), frame)
        seeds = jnp.repeat(seeds, group)
        issued = jnp.tile(jnp.arange(group), batch)
        obs, state, _, _ = frame
        raw = simulator_state(state)
        origin, initial_sight = raw.player_position, visibility(obs)
        initial_context = jnp.stack((raw.player_health, raw.player_drink, raw.inventory.iron_pickaxe,
                                     raw.inventory.diamond), axis=-1)

        def tick(carry, _):
            f, accumulated = carry
            obs, state, hidden, done = f
            hidden, logits, _ = trail.policy(weights, obs, hidden, done)
            residual = worker_residual(worker, obs, jnp.minimum(issued, N_CODES - 1))
            logits = logits + jnp.where(issued[:, None] == PARENT, 0., residual)
            nxt, action = advance(f, seeds, hidden, logits)
            next_obs, next_state, _, ended = nxt
            seen = events(simulator_state(state), simulator_state(next_state),
                          origin, initial_sight, next_obs, ended) & ~done[:, None]
            return (nxt, accumulated | seen), (obs[:, :1345], action)

        (final, flags), (history, actions) = jax.lax.scan(
            tick, (frame, jnp.zeros((len(seeds), len(EVENTS)), bool)), None, length=horizon)
        final_obs, final_state, _, ended = final
        if encode_trajectory_jax is None:
            encoded = jnp.full(ended.shape, -1, jnp.int32)
        else:
            history = jnp.concatenate((history, final_obs[None, :, :1345]), axis=0)
            encoded = encode_trajectory_jax(encoder, history.swapaxes(0, 1), actions.T)
            encoded = jnp.where(ended, -1, encoded)
        result = (flags, encoded, origin, simulator_state(final_state).player_position,
                  initial_context, actions.T, ~ended)
        return tuple(x.reshape((batch, group) + x.shape[1:]) for x in result)

    return jax.jit(reset), jax.jit(prefix), jax.jit(branches)


def world_means(array, world):
    keys, inv = np.unique(world, return_inverse=True)
    totals = np.zeros((len(keys),) + array.shape[1:], dtype=np.float64)
    np.add.at(totals, inv, array)
    counts = np.bincount(inv).reshape((-1,) + (1,) * (array.ndim - 1))
    return totals / counts


def estimate(paired, draws):
    # Each row is a whole world's average paired effect over its surviving anchors.
    boot = 100 * paired[draws].mean(axis=1)
    return {'difference_pp': float(100 * paired.mean()),
            'ci95_pp': np.percentile(boot, [2.5, 97.5]).tolist(),
            'worlds_positive': int(np.sum(paired > 1e-9)),
            'worlds_negative': int(np.sum(paired < -1e-9))}


def sign_tail(differences, direction):
    # One-sided sign test for consistency of the discovery direction across worlds.
    oriented = differences * direction
    wins = np.sum(oriented > 1e-9)
    n = wins + np.sum(oriented < -1e-9)
    if n == 0:
        return 1.
    # scipy evaluates large panels without integer overflow.
    from scipy.stats import binom
    return float(binom.sf(wins - 1, n, .5))


def summarize(data, world_ids, split_by_world, n_draws, seed):
    flags, encoded, ori, end, context, _, alive = data['branches']
    world = data['world']
    anchors = data['anchor']
    means = world_means(flags, world)
    keys = np.unique(world)
    is_test = np.array([split_by_world[int(w)] == 'validation' for w in keys])
    if not is_test.any() or is_test.all():
        raise ValueError('Both selection and validation must include live anchors')
    sel, val = means[~is_test], means[is_test]
    draws = np.random.default_rng(seed).integers(len(val), size=(n_draws, len(val)))
    selected = []
    validation_rows = np.array([split_by_world[int(w)] == 'validation' for w in world])
    for code in range(N_CODES):
        others = [i for i in range(N_CODES) if i != code]
        par_diff = sel[:, code] - sel[:, PARENT]
        other_diff = sel[:, code] - sel[:, others].mean(axis=1)
        a, b = par_diff.mean(0), other_diff.mean(0)
        score = np.where(a*b > 0, np.minimum(abs(a), abs(b)), 0.)
        metric = int(score.argmax())
        direction = 1 if a[metric] >= 0 else -1
        scores = val[:, :, metric]
        from_parent = scores[:, code] - scores[:, PARENT]
        from_others = scores[:, code] - scores[:, others].mean(-1)
        row = {'code': code, 'event': EVENTS[metric], 'direction': direction,
               'selection_score_pp': float(score[metric]*100),
               'validation_command_pct': float(scores[:, code].mean()*100),
               'validation_parent_pct': float(scores[:, PARENT].mean()*100),
               'validation_other_commands_pct': float(scores[:, others].mean()*100),
               'vs_parent': estimate(from_parent, draws), 'vs_other_commands': estimate(from_others, draws),
               'directional_p': max(sign_tail(from_parent, direction), sign_tail(from_others, direction)),
               'example': None}
        # Illustrate a factual paired difference. Take the first such validation anchor in fixed
        # data order so example selection cannot influence the hypothesis or the estimate.
        diff = flags[:, code, metric].astype(int) - flags[:, PARENT, metric].astype(int)
        candidates = np.flatnonzero(validation_rows & (direction * diff > 0))
        if len(candidates):
            i = candidates[0]
            row['example'] = {'world': int(world[i]), 'tick': int(anchors[i]),
                              'start_position': ori[i, code].tolist(), 'command_end': end[i, code].tolist(),
                              'parent_end': end[i, PARENT].tolist(), 'start_health': int(context[i, code, 0]),
                              'start_drink': int(context[i, code, 1]), 'command_event': int(flags[i, code, metric]),
                              'parent_event': int(flags[i, PARENT, metric])}
        selected.append(row)
    # Across the 16 published candidates, control the false discovery family using Holm;
    # both parent and other-command directional tests must pass for each candidate.
    ordered = sorted(selected, key=lambda x: x['directional_p'])
    adjusted = 0.
    for rank, r in enumerate(ordered):
        adjusted = max(adjusted, min(1., (N_CODES-rank) * r['directional_p']))
        r['holm_p'] = adjusted
        direction = r['direction']
        cis_match = all(min(direction*x for x in r[k]['ci95_pp']) > 0
                        for k in ('vs_parent','vs_other_commands'))
        r['replicated'] = bool(r['selection_score_pp'] > 0 and adjusted <= .05 and cis_match)
    report = {'requested_worlds': len(world_ids), 'included_worlds': len(keys),
              'selection_worlds': int((~is_test).sum()), 'validation_worlds': int(is_test.sum()),
              'eligible_anchors': len(anchors), 'validation_anchors': int(validation_rows.sum()),
              'events': list(EVENTS), 'cards': selected}
    if data.get('uses_encoder', (encoded >= 0).any()):
        labels = encoded[validation_rows]
        code_ids = np.arange(N_CODES)
        n = len(labels)
        hits = labels[:, :N_CODES] == code_ids
        parent_hits = labels[:, PARENT, None] == code_ids
        # Count terminal branches as unsuccessful in primary analysis and show reachability
        # conditional on a full window separately. World averages match observable effects.
        wm = lambda x: world_means(x, world[validation_rows])
        command_match = wm(hits)
        parent_match = wm(parent_hits)
        complete = alive[validation_rows, :N_CODES]
        report['encoder_match'] = {
            'command_pct': float(100*command_match.mean()), 'parent_pct': float(100*parent_match.mean()),
            'paired_vs_parent': estimate((command_match-parent_match).mean(-1), draws),
            'valid_command_windows': int(complete.sum()), 'attempted_command_windows': n*N_CODES,
            'agreement_given_full_window_pct': float(100*hits.sum()/complete.sum()) if complete.any() else None,
            'by_code_pct': (100*command_match.mean(0)).tolist(),
            'validation_confusion_counts': [[int((labels[:, issued] == target).sum())
                                            for target in [-1, *range(N_CODES)]] for issued in range(N_CODES+1)]}
    return report


def write_cards(path, summary):
    cards = summary['cards']
    lines = ['# What happened when the agent received each command', '',
             f"The frozen worker ran for {summary['horizon']} steps from the same simulator and SRU states as the ordinary trail policy. "
             f"{summary['selection_worlds']} independent worlds selected one candidate effect per command. "
             f"The table reports the other {summary['validation_worlds']} worlds, with {summary['validation_anchors']} natural starting states.",
             '', 'Each difference is in percentage points. Intervals resample whole validation worlds. '
             'The other-command comparison uses the mean of the 15 alternative commands. '
             'A replicated effect has the discovery direction against both comparators, with intervals excluding zero and a Holm-adjusted sign test at 5%. '
             'A new sighting means the tile type was absent from the starting view and appeared before the branch ended. '
             'Movement uses Manhattan distance from the starting position. Resource gains count any increase during the branch.',
             '', '| Command | Candidate effect | Command | Ordinary policy | Difference, 95% interval | Difference vs other commands, 95% interval | Replicated |',
             '| --- | --- | ---: | ---: | --- | --- | --- |']
    def fmt(x):
        lo, hi = x['ci95_pp']
        return f"{x['difference_pp']:+.1f} [{lo:+.1f}, {hi:+.1f}]"
    for r in cards:
        lines.append(f"| {r['code']} | {r['event']} | {r['validation_command_pct']:.1f}% | "
                     f"{r['validation_parent_pct']:.1f}% | {fmt(r['vs_parent'])} | {fmt(r['vs_other_commands'])} | "
                     f"{'yes' if r['replicated'] else 'unconfirmed'} |")
    if 'encoder_match' in summary:
        m = summary['encoder_match']
        lines.extend(['', f"The discovery encoder recovered the issued command on {m['command_pct']:.1f}% "
                      f"of trials, compared with {m['parent_pct']:.1f}% for ordinary play. "
                      f"The paired difference was {fmt(m['paired_vs_parent'])} percentage points. "
                      f"{m['valid_command_windows']} of {m['attempted_command_windows']} command trials had a full living window."])
    lines.extend(['', '## Paired examples', '', 'Each example is the first held-out starting state where the chosen effect differed in the discovery direction. '
                  'The rates above include all eligible starting states.'])
    for r in cards:
        ex = r['example']
        if ex is not None:
            who = 'the issued command' if ex['command_event'] else 'ordinary play'
            lines.extend(['', f"- Command {r['code']}, world {ex['world']}, tick {ex['tick']}. The event “{r['event']}” occurred only under {who}. "
                          f"Both began at {ex['start_position']} with health {ex['start_health']} and drink {ex['start_drink']}. "
                          f"The command ended at {ex['command_end']} and ordinary play ended at {ex['parent_end']}."])
    path.write_text('\n'.join(lines)+'\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--worker', type=Path, required=True)
    ap.add_argument('--encoder', type=Path, help='Defaults to encoder.npz next to worker')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--worlds', type=int, default=256)
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--seed', type=int, default=714865)
    ap.add_argument('--horizon', type=int, default=20)
    ap.add_argument('--anchor-times', default='0,100,320,700,1400')
    ap.add_argument('--draws', type=int, default=4000)
    ap.add_argument('--world-seeds-file', type=Path)
    args = ap.parse_args()
    times = sorted(set(map(int, args.anchor_times.split(','))))
    if args.worlds < 4 or args.batch < 1 or args.horizon < 1 or min(times)<0 or args.draws < 100:
        ap.error('Use at least 4 worlds, positive batch and horizon, nonnegative anchors, and at least 100 draws')
    from experiments.trajectory_concepts_offline import load_worker, worker_residual, load_encoder, encode_trajectory_jax
    from experiments.trajectory_concepts_ppo import FrozenTrail, parent_paths
    config_path, checkpoint = parent_paths()
    trail = FrozenTrail(config_path)
    weights = trail.load(checkpoint)
    worker = load_worker(args.worker)
    encoder_path = args.encoder or args.worker.with_name('encoder.npz')
    encoder = load_encoder(encoder_path) if args.horizon == 20 else None
    reset, prefix, branches = make_simulation(trail, worker_residual, encode_trajectory_jax if encoder is not None else None, args.horizon)
    if args.world_seeds_file:
        from fixed_world_seeds import read_world_seeds
        world_ids = np.asarray(read_world_seeds(args.world_seeds_file)[:args.worlds], np.uint32)
    else:
        world_ids = np.random.default_rng(args.seed).integers(0, 2**32, args.worlds, dtype=np.uint32)
    if len(np.unique(world_ids)) != args.worlds:
        raise ValueError('World IDs must be unique and the bank must cover the requested sample')
    split = {int(w): ('selection' if i%2==0 else 'validation') for i,w in enumerate(world_ids)}
    args.out.mkdir(parents=True, exist_ok=True)
    collected, worlds, anchors = [], [], []
    for start in range(0, args.worlds, args.batch):
        gids = world_ids[start:start+args.batch]
        seeds = np.resize(gids, args.batch)
        frame, last = reset(seeds), 0
        for tick in times:
            if tick != last:
                frame = prefix(weights, frame, seeds, tick-last)
            last = tick
            live = np.flatnonzero(~np.asarray(frame[3])[:len(gids)])
            if not len(live):
                continue
            result = branches(weights, worker, encoder, frame, seeds)
            collected.append(tuple(np.asarray(x)[live] for x in result))
            worlds.append(gids[live])
            anchors.append(np.full(len(live), tick))
        print(f'Evaluated {start+len(gids)}/{args.worlds} worlds', flush=True)
    if not collected:
        raise RuntimeError('No worlds reached a requested anchor')
    data = {'world': np.concatenate(worlds), 'anchor': np.concatenate(anchors), 'uses_encoder': encoder is not None,
            'branches': tuple(np.concatenate(field) for field in zip(*collected))}
    summary = summarize(data, world_ids, split, args.draws, args.seed+1)
    summary.update(horizon=args.horizon, anchor_times=times, seed=args.seed, worker=str(args.worker.resolve()),
                   encoder=str(encoder_path.resolve()) if encoder is not None else None, parent_checkpoint=str(checkpoint),
                   world_ids_by_split=split, method='Pure trail rollouts at fixed times, including wins while alive. Common action and simulator randomness within each anchor, one trial per command. Equal weight per world and equal weight per surviving anchor within world.')
    with (args.out/'command_branches.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['world', 'split', 'tick', 'command', 'encoded_code', 'alive_at_end', 'start_row',
                         'start_col', 'end_row', 'end_col', 'start_health', 'start_drink', 'start_iron_pickaxe',
                         'start_diamond', 'actions', *EVENTS])
        flags, enc, ori, end, ctx, actions, alive = data['branches']
        for i, (w, tick) in enumerate(zip(data['world'], data['anchor'])):
            for code in range(N_CODES+1):
                writer.writerow([w, split[int(w)], tick, code, enc[i,code], int(alive[i,code]),
                                 *ori[i,code], *end[i,code], *ctx[i,code], ' '.join(map(str,actions[i,code])),
                                 *flags[i,code].astype(int)])
    write_cards(args.out/'goal_cards.md', summary)
    with (args.out/'command_effects.tmp.json').open('w') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
    (args.out/'command_effects.tmp.json').replace(args.out/'command_effects.json')
    print(f"Wrote {args.out/'goal_cards.md'}", flush=True)


if __name__ == '__main__':
    main()
