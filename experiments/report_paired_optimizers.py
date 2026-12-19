"""Report held-out optimizer comparisons for the paired PPO runner."""
import argparse
import json
from pathlib import Path
from statistics import mean
import time

from experiments.summarize_transition_contrast import read_evaluation


def summarize(root):
    cfg = json.loads((root / 'preset.json').read_text())
    ev = cfg['common']['evaluation']
    budget = cfg['common']['budget']['max_steps']
    ppo = cfg['common']['ppo']
    batch = ppo['num_envs'] * ppo['num_steps']
    targets = dict(ev['common_checkpoints'], wallclock=budget)
    results = {}
    for label, target in targets.items():
        pairs = []
        for seed in cfg['seeds']:
            dirs = [root / f'{arm}_seed{seed}' / cfg['architecture'] / f'evaluation_{label}' for arm in cfg['arms']]
            if not all((d/'summary.json').exists() for d in dirs):
                continue
            a, b = (read_evaluation(d, seed) for d in dirs)
            n = ev['final_episodes' if label=='wallclock' else 'common_episodes']
            if a[:2] != b[:2] or len(a[0]) != n or a[1][1] != ((target+batch-1)//batch)*batch:
                raise ValueError(f'Panel or budget mismatch for {label}, seed {seed}')
            pairs.append(dict(seed=seed, adam=a[2], idbd=b[2], episodes_per_arm=n,
                              difference_pp=b[2]['all_22_pct']-a[2]['all_22_pct']))
        if pairs:
            results[label] = dict(pairs=pairs, mean_difference_pp=mean(p['difference_pp'] for p in pairs))
    return results, len(results.get('wallclock',{}).get('pairs',[])) == len(cfg['seeds']) and len(results)==len(targets) and all(len(r['pairs'])==len(cfg['seeds']) for r in results.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    while True:
        results, complete = summarize(args.study)
        report = dict(primary='250M frozen all-22 completion, averaged equally over matched training seeds',
                      difference='IDBD minus Adam in percentage points', complete=complete, checkpoints=results)
        target = args.study/'comparison.json'
        tmp = target.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2)+'\n')
        tmp.replace(target)
        if complete or not args.watch:
            break
        time.sleep(60)


if __name__ == '__main__':
    main()
