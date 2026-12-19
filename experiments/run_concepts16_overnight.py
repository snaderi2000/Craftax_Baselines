"""Run two paired seeds, then measure the causal effect of suppressing learned rules."""
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/'concept_mapping/runs/wide_sru_concepts16_overnight'
TRAINER = STUDY/'trainer'
PRESETS = ROOT/'experiments/ppo_presets'
sys.path.insert(0,str(TRAINER))
from cap_reward_shaped_runs import try_evaluation_lock
from run_reward_shaped_architectures import environment, write_json, checkpoint_ready

SEEDS = (51, 52)
ARMS = ('rules', 'dense')
PARENT = ROOT/'concept_mapping/runs/wide_sru_20p2b_fading_trail/trail/gru'
PANEL = STUDY/'worlds.json'
EVAL_SEED = 28261128


def read(path):
    return json.loads(path.read_text())


def run_cmd(command, log, env=None):
    with log.open('a') as stream:
        subprocess.run([sys.executable,'-u',*map(str,command)],cwd=TRAINER,
                       env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)


def jobdir(mode, seed):
    return STUDY/f'{mode}_{seed}'


def train(mode, seed):
    out=jobdir(mode,seed)
    out.mkdir(exist_ok=True)
    if (out/'launch_manifest.json').exists():
        return
    preset=PRESETS/f'wide_sru_concepts16_{mode}_seed{seed}.json'
    for stage in ['smoke','launch']:
        run_cmd([TRAINER/'run_ppo_study.py','--config',preset,'--out',out,'--'+stage],
                out/(stage+'.log'))


def wait_job(mode, seed, *, checkpoint_only=False):
    out=jobdir(mode,seed)/'gru'
    while True:
        if (out/'progress.json').exists():
            d=read(out/'progress.json')
            if d.get('training_exit_code',0) or d.get('evaluation_failures') or d['state'] in ('failed','complete_with_failures'):
                raise RuntimeError(f'{mode} {seed} failed; see {out}')
            if d.get('final_checkpoint') and checkpoint_ready(Path(d['final_checkpoint'])) and (
                    checkpoint_only or (out/'evaluation_wallclock/summary.json').is_file()):
                if int(Path(d['final_checkpoint']).name) <= int(Path(d['resumed_from']).name):
                    raise RuntimeError(f'{mode} {seed} has no trained checkpoint')
                return Path(d['final_checkpoint'])
            if d['state'] in ('wall_clock_complete','complete'):
                raise RuntimeError(f'{mode} {seed} finished without expected results; see {out}')
        time.sleep(10)


@contextmanager
def device(gpu):
    while True:
        lock=try_evaluation_lock(gpu)
        if lock is not None:
            free=int(subprocess.check_output(['nvidia-smi','--id',str(gpu),'--query-gpu=memory.free',
                                              '--format=csv,noheader,nounits'],text=True))
            if free>=14000: break
            lock.close()
        time.sleep(10)
    with lock:
        yield environment(gpu)


def evaluate(label, config, checkpoint, gpu):
    out=STUDY/label
    if (out/'summary.json').exists():return
    with device(gpu) as env:
        run_cmd([TRAINER/'evaluate_reward_shaped_ppo.py','--checkpoint',checkpoint,'--config-json',config,
                 '--out',out,'--seed',EVAL_SEED,'--batch',64,'--world-seeds-file',PANEL,'--temperature',1],
                STUDY/(label+'.log'),env)


def rule_checks(seed):
    checkpoint=wait_job('rules',seed,checkpoint_only=True)
    job=jobdir('rules',seed)
    config=read(job/'gru/inference_config.json')
    tasks=[]
    for name in ('derived_off','residual_off'):
        path=job/(name+'.json')
        write_json(path,{**config,'SRU_CONCEPT_ABLATION':name})
        tasks.append((f'{name}_{seed}',path,checkpoint,1 if name=='derived_off' else 2))
    if seed==SEEDS[0]:
        tasks.append(('parent',PARENT/'inference_config.json',Path(read(PARENT/'progress.json')['final_checkpoint']),3))
    with ThreadPoolExecutor() as pool:
        futures=[pool.submit(evaluate,*a) for a in tasks]
        cpu_env={**os.environ,'JAX_PLATFORMS':'cpu','OPENBLAS_NUM_THREADS':'1'}
        run_cmd([Path(__file__).resolve(),'--export',checkpoint,job/'rulebook.json'],
                job/'export.log',cpu_env)
        for f in futures:f.result()


def summarize(seed):
    paths={'rules':jobdir('rules',seed)/'gru/evaluation_wallclock','dense':jobdir('dense',seed)/'gru/evaluation_wallclock',
           'derived_off':STUDY/f'derived_off_{seed}','residual_off':STUDY/f'residual_off_{seed}','parent':STUDY/'parent'}
    panel=read(PANEL)['world_seeds']
    tables={}
    for label,path in paths.items():
        with (path/'episodes.csv').open() as src:
            records={int(r['world_seed']):r for r in csv.DictReader(src)}
        if len(records)!=len(panel) or set(records)!=set(panel):raise RuntimeError('Mismatched evaluation worlds')
        tables[label]=[records[s] for s in panel]
    for a,b in zip(tables['residual_off'],tables['parent']):
        if (a['all_22'],a['length'],a['original_return'])!=(b['all_22'],b['length'],b['original_return']):
            raise RuntimeError('Full residual-off did not reproduce the parent episode')
    def column(rows,k):
        return np.array([r[k] in ('1','True','true') for r in rows],dtype=np.int8)
    metrics=('all_22','eat_plant','collect_diamond')
    counts={label:{key:int(column(rows,key).sum()) for key in metrics} for label,rows in tables.items()}
    paired={}
    for other in ('dense','parent','derived_off'):
        diff=column(tables['rules'],'all_22')-column(tables[other],'all_22')
        interval=np.random.default_rng(1428).choice(diff,(4000,len(diff))).mean(1)
        paired[other]=dict(gain_points=float(diff.mean()*100),ci95_points=(100*np.quantile(interval,[.025,.975])).tolist(),
                           rules_only=int((diff==1).sum()),other_only=int((diff==-1).sum()))
    steps={a:read(jobdir(a,seed)/'gru/progress.json')['actual_training_steps'] for a in ARMS}
    write_json(STUDY/f'comparison_{seed}.json',dict(training_seed=seed,worlds=len(panel),counts=counts,
                                                     absolute_training_steps=steps,paired_rules_minus_other=paired))


def main():
    def status(stage,**details):
        write_json(STUDY/'overnight_status.json',dict(stage=stage,pid=os.getpid(),time=time.time(),**details))
    with (STUDY/'overnight.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            for seed in SEEDS:
                status('validating_and_launching',training_seed=seed)
                with ThreadPoolExecutor(max_workers=3) as pool:
                    starts=[pool.submit(train,a,seed) for a in ARMS]
                    for f in starts:f.result()
                    status('training_and_evaluation',training_seed=seed)
                    checks=pool.submit(rule_checks,seed)
                    for a in ARMS:wait_job(a,seed)
                    checks.result()
                summarize(seed)
            status('complete')
        except Exception as e:
            status('failed',error=str(e))
            raise


if __name__=='__main__':
    if sys.argv[1:2]==['--export']:
        import orbax.checkpoint as ocp
        from concept_rules import export_rulebook
        ckpt=Path(sys.argv[2]); payload=ckpt/'default' if (ckpt/'default').is_dir() else ckpt
        params=ocp.PyTreeCheckpointer().restore(str(payload))['params']['params']
        destination=Path(sys.argv[3])
        write_json(destination,export_rulebook(params['concept_adapter']))
        with device(1) as audit_env:
            audit_env.pop('JAX_PLATFORMS',None)
            run_cmd([ROOT/'experiments/audit_concepts16.py','--checkpoint',ckpt,
                     '--config-json',destination.parent/'gru/inference_config.json',
                     '--world-seeds-file',STUDY/'diagnostic_worlds.json',
                     '--out',destination.parent/'concept_audit.json'],
                    destination.parent/'concept_audit.log',audit_env)
    else:
        main()
