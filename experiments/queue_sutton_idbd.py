"""Run the original-equation optimizer against the four existing matched Adam controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from run_reward_shaped_architectures import ROOT, PYTHON, write_json
from run_ppo_study import require_free
from cap_reward_shaped_runs import try_evaluation_lock


def read(path):
    return json.loads(path.read_text())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--config', type=Path, required=True)
    cli.add_argument('--prepare', action='store_true')
    args = cli.parse_args()
    cfg = read(args.config)
    runs = ROOT / 'concept_mapping/runs'
    parent = runs / cfg['matched_study']
    root = runs / cfg['name']
    root.mkdir(exist_ok=True)
    with (root/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        group = read(parent/'preset.json')
        if cfg['seeds'] != group['seeds'] or cfg['reference_arm']!='adam':
            raise ValueError('Follow-up requires the matched Adam seed panel')
        def persist(path, obj):
            if path.exists() and read(path)!=obj:
                raise ValueError(f'Different configuration already exists at {path}')
            write_json(path,obj)
        persist(root/'request.json',cfg)
        persist(root/'preset.json',{**group,'name':cfg['name'],'arms':{'adam':{},'idbd':cfg['overrides']}})
        def worker(seed):
            control = parent / f'adam_seed{seed}'
            reference = root / control.name
            if not reference.exists():
                reference.symlink_to(control, target_is_directory=True)
            if reference.resolve()!=control.resolve():
                raise ValueError(f'Unexpected control {reference}')
            job = root / f'idbd_seed{seed}'
            job.mkdir(exist_ok=True)
            original = read(control/'preset.json')
            job_cfg = {**original, 'name': cfg['name'], 'ppo':{**original['ppo'],**cfg['overrides']}}
            preset = job/'preset.json'
            persist(preset, job_cfg)
            gpu = original['architectures'][0]['train_gpu']
            def stage(label,**extra):
                write_json(job/'queue_status.json',dict(stage=label,gpu=gpu,seed=seed,**extra))
            def run(action):
                with (job/f'queue_{action}.log').open('a') as log:
                    subprocess.run([PYTHON,'-u',str(ROOT/'run_ppo_study.py'),'--config',str(preset),
                                    '--out',str(job),'--'+action],cwd=ROOT,env={**os.environ,'WANDB_MODE':'online'},
                                   stdout=log,stderr=subprocess.STDOUT,check=True)
            if (job/'launch_manifest.json').exists():
                return
            try:
                run('prepare')
                if args.prepare:
                    return
                stage('queued')
                while True:
                    device_lock = try_evaluation_lock(gpu)
                    if device_lock:
                        with device_lock:
                            try:
                                require_free(gpu)
                            except RuntimeError:
                                pass
                            else:
                                # The Adam controller can release the lock between evaluations.
                                status = read(control/'gru/progress.json')['state']
                                if status in ('complete','complete_with_failures','wall_clock_complete'):
                                    stage('gpu_validation')
                                    run('smoke')
                                    break
                    time.sleep(30)
                run('launch')
                stage('launched')
            except Exception as exc:
                stage('failed',error=str(exc))
                raise
        with ThreadPoolExecutor(max_workers=len(cfg['seeds'])) as pool:
            list(pool.map(worker,cfg['seeds']))


if __name__=='__main__':
    main()
