"""Confirm the final frozen trajectory policies after their primary evaluation finishes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import math
from pathlib import Path
import time

import numpy as np

from cap_reward_shaped_runs import try_evaluation_lock
from experiments.trajectory_concepts_report import atomic, difference
from experiments.trajectory_concepts_study import command, gpu_is_idle, read, run_child, save, utc

PANEL_SEED, EVAL_SEED = 19847113, 3710941
TERMINAL = {'complete', 'partial', 'failed'}
NEAR_DEADLINE = 90 * 60
REPORT_RESERVE = 35


def panels(study, cfg):
    old = set(read(study/'worlds.json')['world_seeds'])
    c = cfg['commands']
    if c.get('world_seeds_file'):
        raw = read(Path(c['world_seeds_file']))
        seen = (raw['world_seeds'] if isinstance(raw, dict) else raw)[:c['worlds']]
    else:
        seen = np.random.default_rng(c['seed']).integers(0, 2**32, c['worlds'], dtype=np.uint32)
    old.update(map(int, seen))
    rng = np.random.default_rng(PANEL_SEED)
    panel = []
    while len(panel) < 1024:
        candidate = int(rng.integers(0, 2**32, dtype=np.uint32))
        if candidate not in old:
            panel.append(candidate)
            old.add(candidate)
    return panel


def jobs(seeds):
    required = {f'{arm}_{s}': (f'{arm}_{s}', 1.) for arm in ('concept','flat') for s in seeds}
    required['parent'] = ('parent', 1.)
    extra = {f'half_{s}': (f'concept_{s}', .5) for s in seeds}
    return required, extra


def missing_sources(study, cfg, required):
    target, worlds = cfg['online']['max_steps'], cfg['online']['eval_worlds']
    missing = []
    for arm in required:
        if arm == 'parent':
            continue
        root = study/arm
        result = root/'evaluation'/str(target)
        if not (result/'summary.json').exists() or not (result/'episodes.csv').exists():
            missing.append(arm)
            continue
        summary = read(result/'summary.json')
        if (summary['worlds'] != worlds or summary['target_steps'] != target
                or not (root/'checkpoints'/f"{summary['actual_steps']}.msgpack").exists()):
            missing.append(arm)
    return missing


def per_job_seconds(study, cfg, required, worlds):
    # Use observed elapsed GPU times and a fixed cold-compile margin. Score fields are unused.
    target = cfg['online']['max_steps']
    ratios = []
    for job in required:
        if job == 'parent':
            continue
        source = study/job
        s = read(source/'evaluation'/str(target)/'summary.json')
        t = (source/'checkpoints'/f"{s['actual_steps']}.msgpack").stat().st_mtime
        ratios.append(max(0., s['updated']-t) / s['worlds'])
    return 180 + max(.20, max(ratios)) * worlds * 1.20


def available_devices(primary, remaining):
    if primary['stage'] in TERMINAL:
        return [6, 7, 0, 1, 2, 3, 4, 5]
    if remaining > NEAR_DEADLINE or primary['stage'] != 'command_tests_and_online_ppo':
        return []
    # The primary study permanently assigns these devices to their named jobs.
    # Only borrow them after those jobs have finished.
    return [g for g, task in ((6,'commands'),(7,'parent'))
            if primary.get('jobs',{}).get(task,{}).get('state') == 'complete']


def try_devices(devices, limit):
    locks = {}
    try:
        for gpu in devices:
            if len(locks) >= limit:
                break
            lock = try_evaluation_lock(gpu)
            if lock is None:
                continue
            try:
                if gpu_is_idle(gpu):
                    locks[gpu] = lock
            finally:
                if gpu not in locks:
                    lock.close()
    except Exception:
        for lock in locks.values():
            lock.close()
        raise
    return locks


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verified(out, name, ids, source, scale, study):
    path = out/name
    if not (path/'verified.json').is_file():
        return None
    check = read(path/'verified.json')
    p = read(path/'provenance.json')
    if (not check['matched_panel'] or check['worlds'] != len(ids) or check['full_episodes'] != len(ids)
            or check['eval_max_steps'] != 10000 or check['episodes_sha256'] != digest(path/'episodes.csv')
            or check['summary_sha256'] != digest(path/'summary.json') or p['residual_scale'] != scale
            or p['source'] != str((study/source).resolve()) or p['eval_seed'] != EVAL_SEED
            or p['evaluated_ids_sha256'] != hashlib.sha256(np.asarray(ids,dtype='<u4').tobytes()).hexdigest()):
        raise ValueError(f'Confirmation provenance or counts disagree for {name}')
    with (path/'episodes.csv').open() as f:
        rows = list(csv.DictReader(f))
    if [int(r['world_seed']) for r in rows] != ids:
        raise ValueError(f'Confirmation row ordering disagrees for {name}')
    matrix = np.array([[int(r[k]) for k in ('all_22','collect_diamond','eat_plant')] for r in rows])
    if check['all_22'] != matrix[:,0].sum():
        raise ValueError(f'Confirmation all-22 total disagrees for {name}')
    return matrix


def report(out, study, cfg, panel, state, plan, notes, missing):
    required, extra = jobs(cfg['seeds'])
    lines = ['# Fresh-world confirmation', '',
             f"Status: {state}. The original deadline is {utc(read(study/'launch.json')['deadline'])}.",
             '', 'Both learned-command managers and flat PPO controls use the prespecified final training milestone. '
             'The original trail policy is the common baseline. All policies receive the same new worlds and action and simulator seed. '
             'Every episode uses the ordinary 10,000-step cap.',
             '', 'The primary endpoint is all 22 achievements. Half-strength is a separate, prespecified exploratory test.']
    if missing:
        lines.extend(['', 'Final primary checkpoints and evaluations still required: '+', '.join(missing)+'.'])
    if plan:
        count = plan['worlds']
        ids = panel[:count]
        lines.extend(['',f'The locked evaluation panel contains {count} fresh worlds. '
                      'Its size was chosen from available time and devices before reading policy scores.',
                      '', '| Policy | Full episodes | All 22 | Diamond | Eat plant |',
                      '| --- | ---: | ---: | ---: | ---: |'])
        data = {}
        for name, (source,scale) in {**required,**extra}.items():
            a = verified(out,name,ids,source,scale,study)
            if a is not None:
                data[name] = a
                fmt = ' | '.join(f'{int(x)}/{count} ({100*x/count:.2f}%)' for x in a.sum(axis=0))
                lines.append(f'| {name} | {count} | {fmt} |')
            else:
                lines.append(f'| {name} | pending | — | — | — |')
        pairs = {}
        lines.extend(['', '| Paired all-22 comparison | Training seed | Difference in percentage points | 95% interval |',
                      '| --- | --- | ---: | --- |'])
        for left, right in (('concept','flat'),('concept','parent'),('half','concept')):
            effects = []
            for seed in cfg['seeds']:
                a, b = f'{left}_{seed}', right if right == 'parent' else f'{right}_{seed}'
                if a not in data or b not in data:
                    continue
                delta = data[a][:,0] - data[b][:,0]
                effects.append(delta)
                stats = difference(delta)
                pairs[f'{a}_minus_{b}'] = stats
                lo, hi = stats['ci95']
                lines.append(f"| {left} minus {right} | {seed} | {stats['points']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
            if len(effects) == len(cfg['seeds']):
                stats = difference(np.mean(effects,axis=0))
                pairs[f'{left}_minus_{right}'] = stats
                lo, hi = stats['ci95']
                lines.append(f"| {left} minus {right} | mean | {stats['points']:+.2f} | [{lo:+.2f}, {hi:+.2f}] |")
        lines.extend(['','Each interval resamples paired worlds. Seed-mean intervals average the two differences in each world first and condition on these two training seeds.'])
        save(out/'results.json',{'worlds':count,'verified':list(data),'paired_all22':pairs})
    if notes:
        lines.extend(['',*['- '+n for n in notes]])
    atomic(out/'REPORT.md','\n'.join(lines)+'\n')
    save(out/'status.json',{'stage':state,'updated':utc(time.time()),'missing_primary':missing,'notes':notes})


def run(study):
    cfg, launch = read(study/'preset.json'), read(study/'launch.json')
    out = study/'followup'
    out.mkdir(exist_ok=True)
    with (out/'scheduler.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        panel = panels(study,cfg)
        panel_file = out/'worlds.json'
        if panel_file.exists() and read(panel_file) != {'world_seeds':panel}:
            raise ValueError('Reserved panel conflicts with the existing immutable panel')
        save(panel_file, {'world_seeds':panel})
        required, extra = jobs(cfg['seeds'])
        plan = read(out/'plan.json') if (out/'plan.json').exists() else None
        deadline = launch['deadline'] - REPORT_RESERVE
        notes = []
        with ThreadPoolExecutor(max_workers=5) as pool:
            running, failures, attempts = {}, {}, {}
            last_status = None
            while True:
                now = time.time()
                remaining = deadline-now
                primary = read(study/'status.json')
                missing = missing_sources(study,cfg,required)
                for gpu, (name, future) in list(running.items()):
                    if future.done():
                        try:
                            future.result()
                        except Exception as exc:
                            if attempts.get(name,0) < 2 and plan and remaining >= plan['est_seconds_per_arm']:
                                notes.append(f'{name} will retry the same panel after an interrupted evaluation: {exc}')
                            else:
                                failures[name] = str(exc)
                                notes.append(f'{name} stopped: {exc}')
                        del running[gpu]
                completed = {name for name in {**required,**extra} if (out/name/'verified.json').exists()}
                needs_primary = [n for n in required if n not in completed and n not in failures]
                pending = list(needs_primary)
                if not needs_primary and all(n in completed for n in required):
                    pending = [n for n in extra if n not in completed and n not in failures]
                pending = [n for n in pending if n not in {x[0] for x in running.values()}]
                state = 'waiting for final primary evaluations' if missing else 'waiting for available GPUs'
                stop = remaining <= 0 or (bool(missing) and primary['stage'] in TERMINAL)
                if not missing and not pending and not running:
                    stop = True
                if stop:
                    # Children stop at deadline; the reserved interval lets verified files settle.
                    if running:
                        for _, future in running.values():
                            try:
                                future.result(timeout=20)
                            except Exception as exc:
                                notes.append(f'A running confirmation did not report completion: {exc}')
                        completed = {n for n in {**required,**extra} if (out/n/'verified.json').exists()}
                    state = 'complete' if all(n in completed for n in required) else 'incomplete'
                    if missing or remaining <= 0:
                        notes.append('The original study deadline or terminal state limited further work.')
                    report(out,study,cfg,panel,state,plan,notes,missing)
                    return
                devices = available_devices(primary, remaining)
                open_devices = [g for g in devices if g not in running]
                if not missing and pending and open_devices:
                    locks = try_devices(open_devices, min(5-len(running),len(pending)))
                    if locks and plan is None:
                        for count in (1024,512):
                            duration = per_job_seconds(study,cfg,required,count)
                            if math.ceil(len(required)/len(locks))*duration <= remaining:
                                plan = {'worlds':count,'est_seconds_per_arm':duration,'initial_devices':list(locks),
                                        'locked_at':utc(now),'required':list(required),'optional':list(extra),
                                        'primary_endpoint':'all_22','exploratory_worker_scale':.5,
                                        'max_time':utc(launch['deadline'])}
                                save(out/'plan.json',plan)
                                break
                    for gpu, held in locks.items():
                        if plan is None or remaining < plan['est_seconds_per_arm']:
                            held.close()
                            continue
                        name = pending.pop(0)
                        source, scale = {**required,**extra}[name]
                        args = command('confirm','--study',study,'--source',source,'--target-step',
                                       0 if source=='parent' else cfg['online']['max_steps'],
                                       '--residual-scale',scale,'--worlds-file',panel_file,'--worlds',plan['worlds'],
                                       '--eval-seed',EVAL_SEED,'--out',out/name)
                        def worker(gpu, held, args, name):
                            with held:
                                run_child(args,out/f'{name}.log',deadline,gpu,lock=held)
                            if not (out/name/'verified.json').exists():
                                raise RuntimeError('Evaluation ended without verified results')
                        attempts[name] = attempts.get(name,0)+1
                        running[gpu] = (name,pool.submit(worker,gpu,held,args,name))
                if running:
                    state = 'running '+', '.join(x[0] for x in running.values())
                elif not missing and primary['stage'] in TERMINAL:
                    min_left = plan['est_seconds_per_arm'] if plan else per_job_seconds(study,cfg,required,512)
                    if remaining < min_left:
                        notes.append('The remaining time is shorter than the prespecified evaluation time estimate.')
                        report(out,study,cfg,panel,'complete' if all(n in completed for n in required) else 'incomplete',plan,notes,missing)
                        return
                signature = (state,tuple(sorted(completed)),tuple(missing),tuple(notes))
                if last_status != signature:
                    report(out,study,cfg,panel,state,plan,notes,missing)
                    last_status = signature
                time.sleep(max(0,min(30,deadline-time.time())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,required=True)
    run(parser.parse_args().study.resolve())
