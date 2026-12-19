"""Report paired all-achievement outcomes for the trajectory-concept extensions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experiments.trajectory_concepts_report import atomic, difference


# The comparison and evaluation budget for each intervention are fixed before looking at wins.
COMPARISONS = (
    ('attention', 'current_only', 'Event attention', 'Current manager token only'),
    ('prior', 'concept', 'Learned command prior', 'Original 20-step manager'),
    ('hold10', 'concept', '10-step commands', 'Original 20-step manager'),
    ('hold40', 'concept', '40-step commands', 'Original 20-step manager'),
    ('erase', 'attention', 'Erased event history', 'Intact event attention'),
)
N_WORLDS = 512


def read(path):
    return json.loads(path.read_text())


def binary(raw):
    s = str(raw).strip().lower()
    if s in ('true','1','1.0'):
        return 1
    if s in ('false','0','0.0'):
        return 0
    raise ValueError(f'Invalid binary value {raw!r}')


def endpoint(directory, steps, worlds, expected_salt, issues):
    if directory is None:
        return None
    loc = directory/'evaluation'/str(steps)
    if not (loc/'episodes.csv').is_file():
        return None
    try:
        with (loc/'episodes.csv').open() as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) < len(worlds):
            return None
        ids = [int(r['world_seed']) for r in rows]
        if len(set(ids)) != len(ids) or ids[:len(worlds)] != worlds:
            raise ValueError('Panel differs from the prespecified ordered primary worlds')
        if (loc/'summary.json').is_file():
            meta = read(loc/'summary.json')
            if int(meta.get('target_steps',steps)) != steps or int(meta.get('worlds',len(rows))) != len(rows):
                raise ValueError('Milestone or row count differs from summary')
            if expected_salt is not None and int(meta.get('eval_seed',expected_salt)) != expected_salt:
                raise ValueError('Evaluation action/dynamics seed differs from primary')
            if int(meta.get('eval_max_steps',10000)) != 10000:
                raise ValueError('The evaluation episode cap differs from 10,000')
        rows = rows[:len(worlds)]
        if not all(binary(r['terminal']) for r in rows):
            raise ValueError('An evaluation episode ended before natural termination')
        return np.asarray([[binary(r[k]) for k in ('all_22','collect_diamond','eat_plant')] for r in rows],
                          dtype=np.int32)
    except (ValueError, KeyError, TypeError) as exc:
        issues.append(f'{directory.name} at {steps:,} steps: {exc}.')
        return None


def fmt(stats):
    a,b = stats['ci95']
    return f"{stats['points']:+.2f} [{a:+.2f}, {b:+.2f}]"


def prior_evidence(out):
    loc = out/'prior/metrics.json'
    if not loc.is_file():
        return []
    metrics = read(loc)
    test = metrics.get('scores',{}).get('test',{})
    lines = ['', '## Command prediction on archived worlds', '',
             f"The test split contains {test.get('clips','unreported')} held-out clips in {test.get('worlds','unreported')} worlds. "
             'Accuracy measures prediction of the code assigned to a recorded clip.',
             '', '| Predictor | Code accuracy | Mean log loss |', '| --- | ---: | ---: |']
    for name,row in test.items():
        if isinstance(row,dict) and 'code_accuracy' in row and 'action_code_logloss' in row:
            lines.append(f"| {name.replace('_',' ')} | {row['code_accuracy']:.2%} | {row['action_code_logloss']:.3f} |")
    return lines


def report(out):
    out = Path(out)
    plan = read(out/'plan.json')
    primary = Path(plan['primary'])
    seeds = [int(s) for s in plan['seeds']]
    steps = int(plan['max_steps'])
    panel = read(primary/'worlds.json')
    worlds = (panel['world_seeds'] if isinstance(panel,dict) else panel)[:N_WORLDS]
    if len(worlds) != N_WORLDS or len(set(worlds)) != N_WORLDS:
        raise ValueError(f'Primary panel needs {N_WORLDS} distinct worlds')
    cfg = read(primary/'preset.json') if (primary/'preset.json').is_file() else {}
    salt = cfg.get('online',{}).get('eval_seed')
    directories = {(j['variant'],int(j['seed'])):out/j['name'] for j in plan['jobs']}
    for s in seeds:
        directories['concept',s] = primary/f'concept_{s}'
    issues, cache = [], {}
    def result(arm, seed, t):
        key = (arm, seed, t)
        if key not in cache:
            cache[key] = endpoint(directories.get((arm,seed)), t, worlds, salt, issues)
        return cache[key]
    rows, records = [], {}
    for treatment, control, t_label, c_label in COMPARISONS:
        group = {'intervention':treatment,'control':control,'seeds':{}}
        enddiff, gaindiff = [], []
        for s in seeds:
            treated, base = result(treatment,s,steps), result(control,s,steps)
            missing = [name for name,p in ((treatment,treated),(control,base)) if p is None]
            if missing:
                group['seeds'][s] = {'pending':missing}
                rows.append(f'| {t_label} vs {c_label} | {s} | — | — | Pending ({", ".join(missing)}) | — |')
                continue
            d = treated[:,0]-base[:,0]
            enddiff.append(d)
            t0,c0 = result(treatment,s,0),result(control,s,0)
            estimate = difference(d)
            row = {'worlds':len(d),'all22_difference':estimate,
                   'intervention_counts':dict(zip(('all22','diamond','plant'),map(int,treated.sum(0)))),
                   'control_counts':dict(zip(('all22','diamond','plant'),map(int,base.sum(0)))),
                   'intervention_only_wins':int((d>0).sum()),'control_only_wins':int((d<0).sum())}
            gain = '—'
            if t0 is not None and c0 is not None:
                dg = d-(t0[:,0]-c0[:,0])
                gaindiff.append(dg)
                row['all22_gain_minus_control_gain'] = difference(dg)
                gain = fmt(row['all22_gain_minus_control_gain'])
            group['seeds'][s] = row
            rows.append(f'| {t_label} vs {c_label} | {s} | {treated[:,0].sum()}/{len(d)} | '
                        f'{base[:,0].sum()}/{len(d)} | {fmt(estimate)} | {gain} |')
        if len(enddiff)==len(seeds):
            group['mean_all22_difference'] = difference(np.mean(enddiff,axis=0))
            gain = '—'
            if len(gaindiff)==len(seeds):
                group['mean_all22_gain_minus_control_gain'] = difference(np.mean(gaindiff,axis=0))
                gain = fmt(group['mean_all22_gain_minus_control_gain'])
            rows.append(f"| {t_label} vs {c_label} | mean | — | — | {fmt(group['mean_all22_difference'])} | {gain} |")
        records[treatment] = group
    lines = ['# Craftax trajectory extensions', '',
             f'Each comparison targets {steps:,} new environment steps per trained policy. '
             f'All-22 wins are counted on the same {len(worlds)} held-out worlds, using the original evaluation seed and regular episode resets. '
             'Each interval is a 95% bootstrap interval in percentage points. The seed mean averages effects within each world before resampling worlds '
             'and describes these training seeds.',
             '', '| Intervention vs control | Training seed | Intervention wins | Control wins | All-22 difference [95% interval] | Difference in gains since step zero [95% interval] |',
             '| --- | --- | ---: | ---: | --- | --- |', *rows, '',
             'The gain column subtracts the step-zero gap between the same policies on the same worlds. '
             'A dash means that the paired starting evaluations are unavailable or that a count does not apply. '
             'The command duration also sets how often the manager can choose another command. '
             'These exploratory comparisons share evaluation worlds and use unadjusted intervals. '
             'Selecting a variant on this panel calls for confirmation on fresh worlds.']
    state = read(out/'state.json') if (out/'state.json').is_file() else {}
    if state:
        lines.extend(['','## Queue status','',f"The queue reports `{state.get('stage',state.get('status','unspecified'))}`."])
        statuses = state.get('jobs',{})
        if isinstance(statuses,list):
            statuses = {item['name']:item for item in statuses}
        if statuses:
            lines.append('')
        for label,entry in statuses.items():
            message = entry.get('state',entry.get('status',entry.get('stage','pending'))) if isinstance(entry,dict) else str(entry)
            lines.append(f'- {label} is marked `{message}`.')
    lines.extend(prior_evidence(out))
    if issues:
        lines.extend(['','## Unusable evaluations','',*['- '+i for i in issues]])
    payload = {'nominal_online_steps':steps,'worlds':worlds,'evaluation_seed':salt,'training_seeds':seeds,
               'comparisons':records,'unusable_evaluations':issues}
    atomic(out/'comparisons.json',json.dumps(payload,allow_nan=False,indent=2)+'\n')
    atomic(out/'REPORT.md','\n'.join(lines)+'\n')
    return payload


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    report(p.parse_args().out)
