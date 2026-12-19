"""Expand a matched-seed study into independent jobs using the shared PPO runner."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import re
import subprocess

from ppo_experiment_config import Experiment
from run_reward_shaped_architectures import ROOT, PYTHON, write_json


def entry(args, config):
    if args.queue or args.queue_worker or args.smoke_gpu is not None or args.smoke_gpus:
        raise ValueError('Paired studies use their configured GPU lanes for prepare, smoke and launch')
    out = (args.out or ROOT / 'concept_mapping/runs' / config['name']).resolve()
    arms, seeds, devices = config['arms'], config['seeds'], config['devices']
    if (len(arms) < 2 or len(set(seeds)) != len(seeds) or not seeds
            or len(devices) != len(arms) * len(seeds) or len(set(devices)) != len(devices)
            or any(not re.fullmatch(r'[a-zA-Z0-9_-]+', arm) for arm in arms)):
        raise ValueError('Provide named arms, distinct seeds, and one distinct GPU per arm and seed')
    jobs = []
    for seed_index, seed in enumerate(seeds):
        for arm_index, (arm, overrides) in enumerate(arms.items()):
            gpu = devices[seed_index * len(arms) + arm_index]
            name = f'{arm}_seed{seed}'
            job = out / name
            common = config['common']
            settings = {**common, 'name': f'{config["name"]}_{arm}', 'seed': seed,
                        'architectures': [{'name': config['architecture'], 'train_gpu': gpu,
                                           'evaluation_gpu': gpu}], 'ppo': {**common['ppo'], **overrides}}
            job.mkdir(parents=True, exist_ok=True)
            preset = job / 'preset.json'
            if preset.exists() and json.loads(preset.read_text()) != settings:
                raise ValueError(f'Saved job settings differ: {preset}')
            write_json(preset, settings)
            spec = Experiment.load(preset)
            launched = job / 'launch_manifest.json'
            if launched.exists():
                if args.launch and json.loads(launched.read_text())['config_sha256'] == spec.fingerprint():
                    continue
                raise ValueError(f'Job already launched: {job}')
            jobs.append((gpu, job, preset))
    # Keep the exact protocol alongside the per-seed configs, logs, and frozen evaluations.
    write_json(out / 'preset.json', config)
    if not jobs:
        return
    action = '--launch' if args.launch else '--smoke' if args.smoke else '--prepare'
    cpus = sorted(os.sched_getaffinity(0))
    def run(job_info):
        gpu, job, preset = job_info
        lane = devices.index(gpu)
        lane_cpus = cpus[lane*len(cpus)//len(devices):(lane+1)*len(cpus)//len(devices)] or cpus[:1]
        cmd = ['taskset', '--cpu-list', ','.join(map(str, lane_cpus)), PYTHON, '-u',
               str(ROOT / 'run_ppo_study.py'), '--config', str(preset), '--out', str(job), action]
        log = job / f'{action[2:]}_command.log'
        with log.open('w') as stream:
            run_result = subprocess.run(cmd, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                        env={**os.environ, 'WANDB_MODE': config['wandb_mode']})
        if run_result.returncode:
            raise RuntimeError(f'{action} failed for {job.name}; see {log}')
        print(f'{job.name} {action[2:]} finished, GPU {gpu}', flush=True)
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        list(pool.map(run, jobs))
