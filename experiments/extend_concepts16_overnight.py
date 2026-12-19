"""Continue all four concept adapters from their own pilot checkpoints inside one overnight allocation."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from run_concepts16_overnight import (ARMS, EVAL_SEED, PANEL, PRESETS, ROOT, SEEDS, STUDY, TRAINER,
                                      checkpoint_ready, jobdir, read, run_cmd, write_json)

LONG = STUDY / 'long'
BATCH = 2048 * 64
REPORT = ROOT / 'experiments/report_concepts16_long.py'


def calibrate(now, deadline, rates, smoke_seconds, evaluation_seconds, initial_step):
    """All durations are wall seconds. The lower-throughput arm sets the target for both waves."""
    if len(rates) != 4 or not all(math.isfinite(rate) and rate > 0 for rate in rates):
        raise ValueError('Four positive pilot speeds are required')
    # Four dedicated evaluation GPUs per seed can evaluate both arms and both ablations together.
    report_seconds = math.ceil(1.35 * evaluation_seconds + 180)
    wave_seconds = (deadline - now - report_seconds) / len(SEEDS)
    smoke_reserve = math.ceil(1.45 * smoke_seconds + 120)
    eval_reserve = math.ceil(1.30 * evaluation_seconds + 120)
    train_seconds = wave_seconds - smoke_reserve - eval_reserve - 60
    target_updates = math.floor(max(0, train_seconds) * .98 * min(rates) / BATCH)
    if target_updates < 16:
        raise ValueError('Time remaining is insufficient for two validated matched continuations')
    # Fallbacks provide matched comparisons if either arm reaches its wall-clock cutoff early.
    offsets = sorted({min(16, target_updates), *(max(1, target_updates * i // 10) for i in range(1, 10))})
    return dict(planned_at=now, deadline=deadline, parent_step=initial_step, pilot_sps=rates,
                smoke_reserve_sec=smoke_reserve, final_eval_reserve_sec=eval_reserve,
                report_reserve_sec=report_seconds, training_seconds_per_wave=train_seconds,
                target_step=initial_step + target_updates * BATCH, additional_steps=target_updates * BATCH,
                checkpoints=[initial_step + x * BATCH for x in offsets if x < target_updates],
                wave_deadlines={str(seed):now + (i+1) * wave_seconds for i, seed in enumerate(SEEDS)})


def pilot_stats():
    rates, smokes, evaluations, parents = [], [], [], {}
    for seed in SEEDS:
        for arm in ARMS:
            job = jobdir(arm, seed)
            arch = job/'gru'
            progress = read(arch/'progress.json')
            src = Path(progress['final_checkpoint'])
            if progress.get('training_exit_code') != 0 or progress['state'] != 'complete' or not checkpoint_ready(src):
                raise RuntimeError(f'Pilot failed or has no completed checkpoint: {arch}')
            if int(src.name) != read(PRESETS/f'wide_sru_concepts16_{arm}_seed{seed}.json')['budget']['max_steps']:
                raise RuntimeError(f'Pilot did not complete its specified training budget: {arch}')
            seconds = float(re.findall(r'Time to run experiment\s+([\d.]+)',(arch/'training.log').read_text())[-1])
            rates.append((int(src.name) - int(Path(progress['resumed_from']).name))/seconds)
            launch = read(job/'launch_manifest.json')['time']
            valid = next((job/'smoke').glob('*/validation.json'))
            attempts = [int(p.name.split('_')[1])/1e9 for p in valid.parent.glob('attempt_*')]
            smokes.append(launch-min(attempts))
            evaluations.append(read(arch/'evaluation_wallclock/summary.json')['seconds'])
            parents[f'{arm}_{seed}']=str(src)
    steps = {int(Path(s).name) for s in parents.values()}
    if len(steps) != 1:
        raise RuntimeError('Pilot training budgets differ')
    return rates,max(smokes),max(evaluations),steps.pop(),parents


def wait_pilot(deadline):
    while True:
        progress = read(STUDY/'overnight_status.json')
        if progress['stage']=='complete':
            return
        if progress['stage']=='failed':
            raise RuntimeError('Pilot supervisor failed: '+str(progress))
        if time.time() >= deadline:
            raise TimeoutError('Overnight deadline reached while waiting for pilot')
        pid = progress['pid']
        try:
            os.kill(pid, 0)
            if Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]=='Z':
                raise ProcessLookupError(pid)
        except (FileNotFoundError, ProcessLookupError) as error:
            raise RuntimeError(f'Pilot supervisor {pid} is gone, stage={progress["stage"]}') from error
        time.sleep(15)


def get_plan(deadline):
    stats = pilot_stats()
    plan = calibrate(time.time(),deadline,*stats[:4])
    plan['parents'] = stats[4]
    plan['rollout_seeds'] = {str(seed):1000+seed for seed in SEEDS}
    return plan


def make_preset(plan, arm, seed, latest_launch, cutoff):
    cfg = read(PRESETS/f'wide_sru_concepts16_{arm}_seed{seed}.json')
    cfg.update(name=f'wide_sru_concepts16_long_{arm}_seed{seed}',seed=plan['rollout_seeds'][str(seed)],
               resume_from=plan['parents'][f'{arm}_{seed}'],checkpoint_milestones=plan['checkpoints'])
    cfg['ppo']['lr_horizon_timesteps'] = plan['target_step']
    cfg['budget'].update(max_steps=plan['target_step'],max_hours=(cutoff-latest_launch)/3600,
                         evaluation_reserve_minutes=plan['final_eval_reserve_sec']/60)
    if cfg['budget']['max_hours']*60 <= cfg['budget']['evaluation_reserve_minutes']:
        raise TimeoutError('No training time left in this wave')
    return cfg


def launch_arm(job):
    if (job/'launch_manifest.json').exists():
        return
    if (job/'gru/time_budget_plan.json').exists():
        raise RuntimeError(f'Partially launched study {job}; inspect its controller before recovery')
    config_path = job/'preset.json'
    cutoff = read(job/'timing.json')['overall_cutoff']
    run_cmd([TRAINER/'run_ppo_study.py','--config',config_path,'--out',job,'--smoke'],job/'smoke.log')
    run_cmd([TRAINER/'run_ppo_study.py','--config',config_path,'--out',job,'--launch'],job/'launch.log',
            {**os.environ,'CRAFTAX_STUDY_HARD_DEADLINE':str(cutoff)})


def wait_arm(job, cutoff):
    manifest=read(job/'launch_manifest.json')
    while True:
        p=job/'gru/progress.json'
        if p.exists():
            d=read(p)
            if d.get('training_exit_code',0) or d.get('evaluation_failures') or d['state'] in ('failed','complete_with_failures'):
                raise RuntimeError(f'Extension failed: {p}')
            if d['state'] in ('complete','wall_clock_complete'):
                cp=d.get('final_checkpoint')
                if cp and checkpoint_ready(Path(cp)) and int(Path(cp).name)>int(Path(d['resumed_from']).name):
                    return
                raise RuntimeError(f'Extension ended without an advanced checkpoint: {p}')
        if time.time()>cutoff+60:
            raise TimeoutError(f'Extension exceeded its wave deadline: {job}')
        if not Path(f'/proc/{manifest["jobs"][0]["controller_pid"]}').exists():
            raise RuntimeError(f'Controller exited without reporting completion: {job}')
        time.sleep(10)


def common_step(jobs, parent_step, target):
    available = []
    for job in jobs:
        p=read(job/'gru/progress.json')
        root=Path(p['final_checkpoint']).parent
        available.append({int(k.name) for k in root.iterdir() if k.name.isdigit() and
                          parent_step < int(k.name) <= target and checkpoint_ready(k)})
    shared=set.intersection(*available)
    if not shared:
        raise RuntimeError('Four checkpoints at matching additional step counts were not saved')
    return max(shared)


def long_job(arm,seed):
    return LONG/f'{arm}_{seed}'


def report(seed,step,deadline):
    gpus='0,1,4,5' if seed==SEEDS[0] else '2,3,6,7'
    out=LONG/f'comparison_{seed}'
    command = [sys.executable,'-u',str(REPORT),'--study',str(STUDY),'--rules-dir',str(long_job('rules',seed)),
               '--dense-dir',str(long_job('dense',seed)),'--out',str(out),'--worlds',str(PANEL),
               '--seed',str(EVAL_SEED),'--gpus',gpus,'--checkpoint-step',str(step)]
    with (LONG/f'report_{seed}.log').open('a') as stream:
        remaining=deadline-time.time()
        if remaining<=0:
            raise TimeoutError('Overnight deadline reached before the final reports')
        proc=subprocess.Popen(command,cwd=TRAINER,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            if proc.wait(timeout=remaining) != 0:
                raise RuntimeError(f'Matched report failed for seed {seed}; see {stream.name}')
        except subprocess.TimeoutExpired:
            # Only terminate this stage's own subprocess group; preserve evaluations already written.
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            raise TimeoutError(f'Overnight deadline reached during matched report {seed}')


def main(deadline):
    LONG.mkdir(exist_ok=True)
    def status(stage,**info):
        write_json(LONG/'status.json',dict(stage=stage,time=time.time(),pid=os.getpid(),deadline=deadline,**info))
    with (LONG/'supervisor.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            status('waiting_for_both_pilot_seeds')
            wait_pilot(deadline)
            if not REPORT.is_file():
                raise FileNotFoundError(REPORT)
            path=LONG/'plan.json'
            if path.exists():
                plan=read(path)
                if plan['deadline'] != deadline:
                    raise RuntimeError('Existing plan has a different deadline')
            else:
                plan=get_plan(deadline); write_json(path,plan)
            for seed in SEEDS:
                cutoff=plan['wave_deadlines'][str(seed)]
                latest=time.time()+plan['smoke_reserve_sec']
                jobs=[long_job(arm,seed) for arm in ARMS]
                for arm,job in zip(ARMS,jobs):
                    job.mkdir(exist_ok=True)
                    if not (job/'preset.json').exists():
                        write_json(job/'preset.json',make_preset(plan,arm,seed,latest,cutoff))
                        write_json(job/'timing.json',dict(latest_launch=latest,overall_cutoff=cutoff))
                status('validating_and_launching',seed=seed,target_step=plan['target_step'])
                with ThreadPoolExecutor(max_workers=2) as pool:
                    list(pool.map(launch_arm,jobs))
                    status('training_and_evaluation',seed=seed,target_step=plan['target_step'])
                    list(pool.map(lambda j:wait_arm(j,cutoff),jobs))
            jobs=[long_job(a,s) for s in SEEDS for a in ARMS]
            step=common_step(jobs,plan['parent_step'],plan['target_step'])
            status('paired_reports',selected_common_checkpoint=step,target_step=plan['target_step'])
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(lambda s:report(s,step,deadline),SEEDS))
            status('complete',selected_common_checkpoint=step,target_step=plan['target_step'])
        except Exception as e:
            status('failed',error=str(e));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline',type=float,required=True,help='Absolute UTC Unix timestamp ending the original eight-hour allocation')
    parser.add_argument('--plan-only',action='store_true',help='Read pilot measurements and print the calibrated plan without writes')
    args=parser.parse_args()
    if args.plan_only:
        import json
        print(json.dumps(get_plan(args.deadline),indent=2))
    else:
        main(args.deadline)
