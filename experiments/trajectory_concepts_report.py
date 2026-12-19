"""Summarize paired, fixed-budget all-22 learning curves, including partial runs."""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np


ARMS = ('concept', 'shuffled', 'flat')
METRICS = ('all_22', 'collect_diamond', 'eat_plant')


def atomic(path, content):
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(content)
    temp.replace(path)


def episodes(directory):
    panels = {}
    for summary in directory.glob('evaluation/*/summary.json'):
        folder = summary.parent
        if not folder.name.isdigit() or not (folder/'episodes.csv').is_file():
            continue
        with (folder/'episodes.csv').open() as handle:
            records = list(csv.DictReader(handle))
        panel = {int(row['world_seed']): tuple(int(row[m].lower() in ('1', '1.0', 'true')) for m in METRICS)
                 for row in records}
        if not panel or len(panel) != len(records):
            raise ValueError(f'Duplicate or missing worlds in {folder}')
        panels[int(folder.name)] = panel
    return panels


def matrix(panel, worlds):
    return np.asarray([panel[w] for w in worlds], dtype=float)


def difference(d):
    """Percentage points. Resample worlds, which are shared across policies and time."""
    r = np.random.default_rng(4362001)
    sims = np.concatenate([d[r.integers(0, len(d), size=(64, len(d)))].mean(axis=1) for _ in range(64)])
    return {'points': float(100*d.mean()), 'ci95': (100*np.quantile(sims, [.025,.975])).tolist(),
            'worlds': len(d)}


def report(out, config):
    panels = {s: {a: episodes(out/f'{a}_{s}') for a in ARMS} for s in config['seeds']}
    parent_sets = episodes(out/'parent')
    final = config['online']['max_steps']
    grid = sorted({0, *config['online']['checkpoints'], final})
    lines = ['# Trajectory concepts in Craftax Classic', '',
             'All-22 is the share of fresh worlds in which the policy earns all 22 achievements in one episode. Steps below are new online simulator interactions per policy. Offline discovery uses previously collected experience.', '',
             '| Training seed | Online steps | Learned codes | Shuffled clip labels | Flat PPO |',
             '| --- | ---: | ---: | ---: | ---: |']
    counts, stats = {}, {}
    for seed, arms in panels.items():
        counts[seed] = {}
        for t in sorted(set().union(*(set(arm.keys()) for arm in arms.values()))):
            row = []
            counts[seed][t] = {}
            for a, arm in arms.items():
                if t not in arm:
                    row.append('pending')
                    continue
                m = matrix(arm[t], sorted(arm[t]))
                counts[seed][t][a] = dict(n=len(m), **dict(zip(METRICS, m.sum(0).astype(int).tolist())))
                row.append(f'{m[:,0].mean():.1%} ({int(m[:,0].sum())}/{len(m)})')
            lines.append(f'| {seed} | {t:,} | ' + ' | '.join(row) + ' |')
    if not any(counts.values()):
        lines.extend(['', 'The first frozen-policy evaluation is pending.'])
    parent = next(iter(parent_sets.values()), {})
    if parent:
        hits = int(matrix(parent, sorted(parent))[:,0].sum())
        lines.extend(['', f'The untouched trail SRU completed {hits:,}/{len(parent):,} worlds ({hits/len(parent):.2%}).'])
        for seed, arms in panels.items():
            if 0 in arms['flat']:
                f = arms['flat'][0]
                mismatches = sum(w not in parent or parent[w] != row for w, row in f.items())
                if mismatches:
                    lines.append(f'Parent replay check requires review for seed {seed}. {mismatches}/{len(f)} initial flat-policy records differ on the three reported outcomes.')
    lines.extend(['', '## Paired comparisons', '',
                  'The primary measure is average all-22 completion over the scheduled training budgets, with trapezoidal integration on the fixed world panel. The change from step zero separates further learning from a head start. Intervals resample the same worlds across checkpoints and training seeds. The two training seeds are also reported separately.', ''])
    for ref in ('shuffled', 'flat'):
        shared = []
        for t in grid:
            if not all(t in arms[a] for arms in panels.values() for a in ('concept', ref)):
                break
            shared.append(t)
        if len(shared) < 2:
            continue
        end = shared[-1]
        allsets = [arms[a][t] for arms in panels.values() for a in ('concept', ref) for t in shared]
        worlds = sorted(set.intersection(*(set(p) for p in allsets)))
        if not worlds:
            raise ValueError('No common worlds for learning-curve comparison')
        areas, endpoint, learned = [], [], []
        stats[ref] = {'through_steps':end,'full_budget':end == final,'by_seed': {}}
        lines.append(f'Comparison through {end:,} scheduled interactions per arm and seed.')
        lines.append('')
        for seed, arms in panels.items():
            d = np.stack([matrix(arms['concept'][t], worlds)[:,0] - matrix(arms[ref][t], worlds)[:,0] for t in shared])
            auc = np.trapz(d, x=shared, axis=0)/(shared[-1]-shared[0])
            areas.append(auc)
            learned.append(auc-d[0])
            end_worlds = sorted(set.intersection(*(set(p[a][end]) for p in panels.values() for a in ('concept',ref))))
            last = matrix(arms['concept'][end], end_worlds)-matrix(arms[ref][end], end_worlds)
            endpoint.append(last)
            stats[ref]['by_seed'][seed] = {'curve': difference(auc), 'gain_from_step0': difference(auc-d[0]),
                                           'endpoint': difference(last[:,0])}
        by_metric = {m: difference(np.mean(endpoint, axis=0)[:,i]) for i,m in enumerate(METRICS)}
        pooled = stats[ref]['pooled'] = {'curve': difference(np.mean(areas, axis=0)),
                                         'gain_from_step0': difference(np.mean(learned, axis=0)),
                                         'final': by_metric}
        for label, v in [('average over the curve',pooled['curve']), ('average gain from step zero',pooled['gain_from_step0']),
                         ('all-22 at this budget',by_metric['all_22'])]:
            lo, hi = v['ci95']
            lines.append(f'- Learned codes minus {ref}, {label} {v["points"]:+.2f} percentage points, paired 95% interval [{lo:+.2f}, {hi:+.2f}], {v["worlds"]:,} worlds.')
        for seed, row in stats[ref]['by_seed'].items():
            lines.append(f'- Seed {seed} against {ref}, average curve difference {row["curve"]["points"]:+.2f} points and difference at this budget {row["endpoint"]["points"]:+.2f} points.')
        lines.append('')
    if not stats:
        lines.append('Final paired learning curves are pending.')
    if parent and all(final in p['concept'] for p in panels.values()):
        worlds = sorted(set.intersection(set(parent), *(set(p['concept'][final]) for p in panels.values())))
        if worlds:
            d = np.mean([matrix(p['concept'][final],worlds)[:,0] for p in panels.values()], axis=0)-matrix(parent,worlds)[:,0]
            stats['parent_final'] = v = difference(d)
            lines.append(f'Learned-code final policies minus the original parent {v["points"]:+.2f} points, paired 95% interval [{v["ci95"][0]:+.2f}, {v["ci95"][1]:+.2f}].')
    cards = out/'commands/goal_cards.md'
    if (out/'offline/metrics.json').is_file():
        evidence = json.loads((out/'offline/metrics.json').read_text())
        counts_clip = json.loads((out/'offline/manifest.json').read_text())['clips_per_split']
        scores = evidence['worker_evaluation']['test']
        lines.extend(['', '## What replay taught the worker', '',
                      f'The train, validation and test splits contain {counts_clip["train"]:,}, {counts_clip["validation"]:,} and {counts_clip["test"]:,} 20-step clips.',
                      f'On unseen maps the worker predicted the recorded action with {scores["true_code"]["accuracy"]:.1%} accuracy given its clip code and {scores["shuffled_at_test"]["accuracy"]:.1%} with the codes shuffled at test time. The worker trained with shuffled assignments reached {scores["shuffled_training_control"]["accuracy"]:.1%}.',
                      '[Per-code examples and held-out descriptive signatures](offline/discovery.json)'])
    if cards.exists():
        lines.extend(['', '## What the commands actually did', '', '[Observed effects, paired trials, and goal examples](commands/goal_cards.md)'])
    if (out/'status.json').exists():
        status = json.loads((out/'status.json').read_text())
        lines.extend(['', '## Run status', '', f'The supervisor reports `{status["stage"]}`.'])
        for job, data in status.get('jobs',{}).items():
            if 'error' in data:
                lines.append(f'- {job}: {data["error"]}')
    lines.extend(['', 'A gain over the shuffled worker alone can come from having commands that actually steer. The flat PPO comparison measures the full hierarchical design against direct action learning. The replay comes from an older policy, and the online budgets exclude the cost of collecting that archive.', ''])
    atomic(out/'learning_curves.json',json.dumps({'counts':counts,'comparisons':stats},indent=2)+'\n')
    atomic(out/'REPORT.md','\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    report(args.out, json.loads((args.out/'preset.json').read_text()))
