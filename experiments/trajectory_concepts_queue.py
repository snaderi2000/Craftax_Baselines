"""Queue controlled extensions after existing jobs release their reserved devices."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import threading
import time
import traceback

from cap_reward_shaped_runs import try_evaluation_lock
from run_reward_shaped_architectures import ROOT
from experiments.trajectory_concepts_study import command, gpu_is_idle, read, run_child, save, utc
from experiments.trajectory_concepts_report import ARMS


EXPERIMENTS = {'attention','current_only','prior','hold10','hold40','erase'}
EXT_ROOT = ROOT/'experiments/ppo_presets/trail_trajectory20_extension_queue.json'
FINAL_STATES = {'complete','incomplete','partial','failed'}
SOURCES = ['trajectory_concepts_'+s+'.py' for s in
           ('queue','memory','prior','prior_ppo','extension_report','offline','ppo','study')]


def make_plan(out, preset):
    parent = (ROOT/preset['primary']).resolve()
    cfg = read(parent/'preset.json')
    launch = read(parent/'launch.json')
    if not (parent/'validation.json').exists():
        raise ValueError('Primary study has not passed validation yet')
    if sorted(cfg['seeds']) != sorted(preset['seeds']) or preset['max_steps'] not in cfg['online']['checkpoints']:
        raise ValueError('Seed or endpoint differs from common primary checkpoints')
    if cfg['online']['intermediate_worlds'] != preset['evaluation_worlds']:
        raise ValueError('Extension evaluation must match the baseline world panel')
    ordered = preset['ordered_pairs']
    if set(sum(ordered,[])) != EXPERIMENTS or len(sum(ordered,[])) != len(EXPERIMENTS):
        raise ValueError('Every comparison should occur exactly once')
    jobs = []
    for group in ordered:
        for seed in preset['seeds']:
            for variant in group:
                name = f'{variant}_{seed}'
                job = {'name':name,'seed':seed,'variant':variant,
                       'depends_on':f'attention_{seed}' if variant=='erase' else None}
                jobs.append(job)
                online = {**cfg['online'], 'max_steps':preset['max_steps'],'checkpoints':preset['checkpoints'],
                          'eval_worlds':preset['evaluation_worlds'],'intermediate_worlds':preset['evaluation_worlds']}
                if variant in {'hold10','hold40'}:
                    duration = int(variant[4:])
                    old = cfg['online']['segment_length']
                    online.update(segment_length=duration, num_segments=cfg['online']['num_segments']*old//duration,
                                  gae_lambda=cfg['online']['gae_lambda']**(duration/old))
                (out/name).mkdir(parents=True,exist_ok=True)
                configured = {**cfg,'online':online}
                target = out/name/'preset.json'
                if target.exists() and read(target) != configured:
                    raise ValueError(f'Incompatible previous configuration for {name}')
                save(target,configured)
    plan = {**preset,'primary':str(parent),'deadline':launch['deadline'],'jobs':jobs,
            'worker':str(parent/'offline/worker.npz'),'prior_file':str(out/'prior/prior.npz'),
            'panel':str(parent/'worlds.json'),
            'design':'Same frozen 20.5B trail SRU, same clip worker, same train seeds, real held-out worlds and matched online-step budget. Erase is eval only. Hold-duration arms reuse the 20-step discovery vocabulary.'}
    if (out/'plan.json').exists() and read(out/'plan.json') != plan:
        raise ValueError('Incompatible preexisting plan')
    save(out/'plan.json',plan)
    return plan


def job_args(out, plan, j, smoke_dir=None):
    name,variant,seed = (j[k] for k in ('name','variant','seed'))
    target = out/name
    flags = ['--config',target/'preset.json','--out',smoke_dir/name if smoke_dir else target,
             '--worker',plan['worker'],'--seed',seed]
    mode = 'smoke' if smoke_dir else 'train'
    if variant in ('attention','current_only','erase'):
        if variant=='erase':
            return command('memory',*flags,'--variant','attention','--mode','ablate',
                           '--source',out/f'attention_{seed}','--target-step',plan['max_steps'],
                           '--eval-worlds',plan['evaluation_worlds'])
        return command('memory',*flags,'--variant',variant,'--mode',mode)
    if variant=='prior':
        return command('prior_ppo',*flags,'--prior',plan['prior_file'],'--mode',mode)
    return command('ppo',*flags,'--mode',mode)


def eligible_devices(primary_status, followup_status, remaining):
    # Primary uses a fixed GPU for each arm. A terminal assigned owner frees it.
    stage = primary_status['stage']
    if stage not in FINAL_STATES and stage!='command_tests_and_online_ppo':
        return []
    if stage in FINAL_STATES:
        if followup_status and followup_status.get('stage') not in FINAL_STATES:
            return [3,4,5]  # The confirmation requests 6,7,0,1,2 first.
        return list(range(8))
    jobs = primary_status.get('jobs',{})
    # GPU 6 is available once the CPU command study succeeded. The other seven
    # resources are individually eligible only after their own run marks them complete.
    owners = {6:'commands',7:'parent'}
    for i,seed in enumerate((71,72)):
        owners.update({3*i+k:f'{arm}_{seed}' for k,arm in enumerate(ARMS)})
    return [g for g,owner in owners.items() if jobs.get(owner,{}).get('state')=='complete'
            and not (g in (6,7) and remaining<90*60)]


def validate(out, plan):
    valid = out/'validation'
    valid.mkdir(exist_ok=True)
    sources = {n:hashlib.sha256((ROOT/'experiments'/n).read_bytes()).hexdigest() for n in SOURCES}
    evidence = valid/'passed.json'
    if evidence.is_file():
        if read(evidence)['sources']==sources:
            return
    attempt = valid/f'attempt-{time.time_ns()}'
    # The unchanged base manager and both worker artifacts have already passed primary smoke.
    # Exercise each new policy implementation with an actual optimization step on the parent.
    names = ['attention_71','current_only_71','prior_71']
    selected = [j for j in plan['jobs'] if j['name'] in names]
    def smoke(j):
        dest = attempt/j['name']
        run_child(job_args(out,plan,j,attempt),dest/'smoke.log',min(time.time()+1500,plan['deadline']),smoke=True)
        if read(dest/'progress.json')['stage']!='complete':
            raise RuntimeError(f'Smoke did not complete: {dest}')
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(smoke,selected))
    after = {n:hashlib.sha256((ROOT/'experiments'/n).read_bytes()).hexdigest() for n in SOURCES}
    if sources != after:
        raise RuntimeError('Source changed during validation')
    snap=out/'sources'
    snap.mkdir(exist_ok=True)
    for n in SOURCES:
        shutil.copy2(ROOT/'experiments'/n,snap/n)
    save(evidence,{'sources':sources,'smoke_arms':names,'attempt':str(attempt),'time':utc(time.time())})


def run(out, preset, wait=False):
    from experiments.trajectory_concepts_extension_report import report
    with (out/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX if wait else fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = make_plan(out,preset)
        deadline = plan['deadline']
        primary = Path(plan['primary'])
        statefile = out/'state.json'
        state = read(statefile) if statefile.exists() else {'jobs':{j['name']:{'state':'queued'} for j in plan['jobs']}}
        if state.get('stage')=='complete' or time.time()>=deadline:
            return
        if 'error' in state:
            save(out/f'prior_attempt_{int(time.time())}.json',state)
            state.pop('error')
        mutex = threading.Lock()
        def commit(stage=None):
            with mutex:
                if stage: state['stage'] = stage
                state.update(updated=utc(time.time()),pid=os.getpid(),deadline=utc(deadline))
                save(statefile,state)
        def mark(name,**fields):
            with mutex:
                state['jobs'][name].update(**fields,updated=utc(time.time()))
                save(statefile,state)
        def summary():
            try:
                report(out)
            except Exception:
                with (out/'report_errors.log').open('a') as f:
                    traceback.print_exc(file=f)
        def run_job(j, gpu, held):
            n=j['name']
            with held:
                for attempt in range(2):
                    mark(n,state='running',gpu=gpu,attempt=attempt+1)
                    try:
                        run_child(job_args(out,plan,j),out/n/'training.log',deadline-20,gpu,lock=held)
                        result=read(out/n/'evaluation'/str(plan['max_steps'])/'summary.json')
                        if result['worlds']!=plan['evaluation_worlds']:
                            raise RuntimeError(f'{n} endpoint panel incomplete')
                        mark(n,state='complete')
                        return
                    except Exception as exc:
                        mark(n,state='retrying',detail=repr(exc))
                        if attempt==1 or time.time()>deadline-360:
                            mark(n,state='incomplete',detail=repr(exc))
                            return
                        time.sleep(8)
        commit('preparing'); summary()
        try:
            while not (out/'prior/metrics.json').exists():
                if time.time()>=deadline-600: raise TimeoutError('Prior did not finish in the overnight window')
                time.sleep(5)
            commit('validating')
            validate(out,plan)
            for j in plan['jobs']:
                r=out/j['name']/'evaluation'/str(plan['max_steps'])/'summary.json'
                if r.exists() and read(r).get('worlds')==plan['evaluation_worlds']:
                    mark(j['name'],state='complete')
                elif state['jobs'][j['name']]['state'] not in FINAL_STATES:
                    mark(j['name'],state='queued')
            commit('queued'); summary()
            futures = {}
            last_report = 0
            while time.time()<deadline:
                # Each Popen inherits its GPU lock, so a supervisor restart cannot steal a live task's GPU.
                for gpu,(job,fut,pool) in list(futures.items()):
                    if fut.done():
                        try:
                            fut.result()
                        except Exception as exc:
                            mark(job,state='incomplete',detail=repr(exc))
                        pool.shutdown(wait=False)
                        del futures[gpu]
                pending = [j for j in plan['jobs'] if state['jobs'][j['name']]['state']=='queued']
                ready = [j for j in pending if j['depends_on'] is None or state['jobs'][j['depends_on']]['state']=='complete']
                if not pending and not futures: break
                for j in pending:
                    if j['depends_on'] and state['jobs'][j['depends_on']]['state']=='incomplete':
                        mark(j['name'],state='incomplete',detail='Missing matched attention checkpoint')
                remaining=deadline-time.time()
                fstatus=primary/'followup/status.json'
                free=eligible_devices(read(primary/'status.json'),read(fstatus) if fstatus.exists() else {},remaining)
                if remaining >= preset['evaluation_reserve_minutes']*60:
                    for gpu in free:
                        if gpu in futures or not ready: continue
                        held=try_evaluation_lock(gpu)
                        if held is None: continue
                        try:
                            idle=gpu_is_idle(gpu)
                        except Exception:
                            held.close()
                            continue
                        if not idle:
                            held.close(); continue
                        job=ready.pop(0)
                        n=job['name']
                        mark(n,state='starting',gpu=gpu)
                        pool=ThreadPoolExecutor(max_workers=1)
                        futures[gpu]=(n,pool.submit(run_job,job,gpu,held),pool)
                commit('running' if futures else 'queued')
                if time.time()-last_report>=60:
                    summary()
                    last_report=time.time()
                time.sleep(max(.2,min(15,deadline-time.time())))
            for n, f, pool in futures.values():
                try: f.result(timeout=20)
                except Exception as exc: mark(n,state='incomplete',detail=repr(exc))
                pool.shutdown(wait=False)
            complete=all(x['state']=='complete' for x in state['jobs'].values())
            commit('complete' if complete else 'overnight_window_ended')
        except BaseException as exc:
            with mutex:
                state['error']=repr(exc)
            commit('failed')
            raise
        finally:
            summary()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=EXT_ROOT)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--wait',action='store_true',help='Adopt queued work when the previous queue supervisor exits.')
    args=parser.parse_args()
    preset=read(args.config)
    out=(args.out or ROOT/'concept_mapping/runs'/preset['name']).resolve()
    out.mkdir(parents=True,exist_ok=True)
    if args.prepare:
        plan=make_plan(out,preset)
        print(f"Prepared {len(plan['jobs'])} extension jobs in {out}")
    else:
        run(out,preset,args.wait)
