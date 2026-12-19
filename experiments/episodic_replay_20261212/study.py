"""Manually run one episodic-replay stage on one idle Darnassus GPU.

Record once on development seed 190. Reuse the same stream for offline
comparisons with and without reward triggers. After reviewing those results,
run a smoke test of each chosen arm before launching that arm with --stage
train --seed 191 (or 192, 193) --offline-reviewed. No polling or dispatch.
"""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys


SRC = Path(__file__).resolve().parent
RUNS = SRC.parents[1] / 'concept_mapping' / 'runs'
PREVIOUS = ('native_replay_research_20261212', 'native_dyna_search_200m_20261212')
ARMS = ('raw', 'protected', 'window', 'chain', 'shuffle', 'contrast', 'random', 'disagreement')
BUDGET = {'record': (256, 1), 'smoke': (12, 4), 'train': (12207, 1024)}
DEV = 190
BATCH = 256 * 64


def check(ok, message):
    if not ok:
        raise RuntimeError(message)


def read(path):
    return json.loads(path.read_text())


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def fingerprint():
    """Cover the executable snapshot and presets, excluding logs and outputs."""
    digest = hashlib.sha256()
    files = list(SRC.glob('*.py'))
    for folder in ('experiments', 'models', 'logz'):
        files.extend((SRC / folder).rglob('*.py'))
    files.extend((SRC / 'experiments' / 'ppo_presets').rglob('*.json'))
    for path in sorted(files):
        digest.update(str(path.relative_to(SRC)).encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def predecessors():
    for name in PREVIOUS:
        base = RUNS / name
        finished = base / 'finished.json'
        check(finished.is_file() and read(finished)['diagnostics'] in ('complete', 'partial', 'failed'),
              f'Predecessor has not finished: {base}')
        plan = read(base / 'plan.json')
        check(plan['python'] == sys.executable, f'Use the predecessor Python at {plan["python"]}')
        check(plan['jobs'], f'Empty predecessor plan: {base}')
        for job in plan['jobs']:
            folder = (base / 'smoke' / f'gpu-{job["gpu"]}' if job.get('stage') == 'smoke'
                      else base / f'seed-{job["seed"]}')
            status = folder / (job['arm'] + '.status.json')
            actual = read(status)
            check(actual['status'] in ('verified', 'failed') and
                  all(actual[k] == job[k] for k in ('gpu', 'stage', 'seed', 'arm') if k in job),
                  f'Predecessor job has not finished: {status}')


def target(args, stage):
    seed = args.seed if stage == 'train' else DEV
    arm = 'raw' if stage in ('record', 'offline') else args.arm
    suffix = '-no-reward' if stage != 'record' and args.no_reward_trigger else ''
    return args.root / stage / f'seed-{seed}' / (arm + suffix)


def command(args, out):
    cmd = [sys.executable, '-u']
    if args.stage == 'offline':
        cmd += ['-m', 'experiments.offline_episodic', '--data', str(target(args, 'record') / 'stream')]
    else:
        updates, episodes = BUDGET[args.stage]
        cmd += [str(SRC / 'experiments' / 'train_200m.py'), '--mode', 'raw',
                '--episodic', args.arm, '--seed', str(args.seed),
                '--eval-seed', str(2026121220 + args.seed - DEV),
                '--updates', str(updates), '--episodes', str(episodes)]
    cmd += ['--out', str(out)]
    if args.no_reward_trigger:
        cmd.append('--no-reward-trigger')
    if args.stage == 'record':
        cmd.append('--record')
    return cmd


def prerequisites(args, source):
    def verified(stage, arm):
        path = target(args, stage)
        status = read(path.with_suffix('.status.json'))
        check(status['status'] == 'verified' and status['stage'] == stage and
              status['seed'] == DEV and status['arm'] == arm,
              f'Missing verified {stage} run at {path}')
        if stage != 'record':
            check(status['reward_trigger'] == (not args.no_reward_trigger)
                  and status['source_sha256'] == source,
                  f'Changed code or reward trigger since {stage} at {path}')
        return path

    if args.stage == 'offline':
        check(read(verified('record', 'raw') / 'stream' / 'manifest.json'),
              'Missing development stream manifest')
    if args.stage == 'train':
        check(args.offline_reviewed, 'Review the offline results and supply --offline-reviewed')
        check(read(verified('offline', 'raw') / 'results.json'), 'Missing offline results')
        smoke = verified('smoke', args.arm)
        verify_training(smoke, 'smoke', args.arm, DEV, not args.no_reward_trigger)


def verify_training(out, stage, arm, seed, reward_trigger):
    updates, episodes = BUDGET[stage]
    steps = updates * BATCH
    eval_seed = 2026121220 + seed - DEV
    recipe = read(out / 'recipe.json')
    expected = dict(mode='raw', episodic=arm, reward_trigger=reward_trigger, updates=updates,
                    training_seed=seed, evaluation_seed=eval_seed, episodes=episodes,
                    world_reset='on_demand', probe_lanes=[0, 1, 2, 3], test_lanes=[4, 5, 6, 7])
    check(all(recipe[k] == v for k, v in expected.items()), f'Incorrect recipe at {out}')
    probe = arm if arm in ('random', 'disagreement') else 'off'
    cfg = recipe['config']
    check(cfg.get('EPISODIC_PROBE', 'off') == probe and cfg['DEATH_PENALTY'] == 2
          and not cfg['MOTION_INPUTS'] and cfg['BRANCH_SEARCH'] == 'transformer'
          and cfg['ONLINE_BRANCH_REPLAY'], 'Unexpected training configuration')
    check('Confirmed PPO roundtrip' in out.with_suffix('.log').read_text(), 'Policy reload failed')
    count = 0
    with (out / 'history.jsonl').open() as history:
        for count, line in enumerate(history, 1):
            item = json.loads(line)
            check(item['steps'] == count * BATCH and math.isfinite(item['loss'])
                  and 0 <= item['ratio_error'] <= 1e-3
                  and item.get('probe_count', 0) == (124 if probe != 'off' else 0),
                  f'Invalid history at update {count}')
    check(count == updates, 'Training did not reach the requested budget')
    frozen = read(out / f'inference-{steps}.json')
    check(not frozen['ONLINE_BRANCH_REPLAY'] and frozen.get('EPISODIC_PROBE', 'off') == 'off'
          and frozen['BRANCH_SEARCH'] == 'transformer'
          and frozen['BRANCH_MODEL'] == str(out / f'world-{steps}.msgpack'),
          'Evaluation must use the frozen planner without interventions')
    summary = read(out / 'final_eval' / 'summary.json')
    check(summary['episodes'] == episodes and summary['evaluation_seed'] == eval_seed
          and summary['training_seed'] == seed and summary['training_steps'] == steps
          and summary['checkpoint'] == str(out / 'policies' / str(steps))
          and summary['temperature'] == 1 and 0 <= summary['all_22_success_pct'] <= 100,
          'Incorrect final evaluation')
    with (out / 'final_eval' / 'episodes.csv').open() as rows:
        check(sum(1 for _ in csv.DictReader(rows)) == episodes, 'Incomplete evaluation rows')


def run(args):
    out = target(args, args.stage)
    status, log = out.with_suffix('.status.json'), out.with_suffix('.log')
    check(not any(p.exists() for p in (out, status, log)), f'Existing run at {out}')
    source = fingerprint()
    prerequisites(args, source)
    predecessors()
    gpu = str(args.gpu)
    with open(f'/tmp/craftax-ppo-evaluation-gpu{gpu}.lock', 'a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f'GPU {gpu} is reserved') from None
        memory = subprocess.check_output(
            ['nvidia-smi', '-i', gpu, '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
            text=True)
        check(int(memory) < 100, f'GPU {gpu} is in use')
        out.parent.mkdir(parents=True, exist_ok=True)
        check(shutil.disk_usage(out.parent).free > 10 * 1024**3, 'Less than 10 GiB free')
        cmd = command(args, out)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OPENBLAS_NUM_THREADS='1',
                   OMP_NUM_THREADS='1', PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                   WANDB_MODE='disabled', XLA_PYTHON_CLIENT_PREALLOCATE='false',
                   XLA_FLAGS='--xla_gpu_autotune_level=0')
        env.pop('JAX_PLATFORMS', None)
        record = dict(stage=args.stage, arm=args.arm, seed=args.seed, gpu=args.gpu,
                      reward_trigger=not args.no_reward_trigger, source_sha256=source,
                      offline_reviewed=args.offline_reviewed, command=cmd, started=now())
        with status.open('x') as f:
            json.dump(dict(record, status='running'), f, indent=2)
        print(f'Starting {args.stage} on GPU {gpu}. Log at {log}', flush=True)
        try:
            with log.open('x') as f:
                subprocess.run(cmd, cwd=SRC, env=env, stdout=f, stderr=subprocess.STDOUT,
                               pass_fds=(lock.fileno(),), check=True)
            check(source == fingerprint(), 'Source changed during execution')
            if args.stage == 'record':
                check(read(out / 'stream' / 'manifest.json'), 'Empty stream manifest')
            elif args.stage == 'offline':
                check(read(out / 'results.json'), 'Empty offline results')
            else:
                verify_training(out, args.stage, args.arm, args.seed, not args.no_reward_trigger)
            record.update(status='verified')
        except BaseException as exc:
            record.update(status='failed', reason=str(exc))
            raise
        finally:
            tmp = status.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(record, finished=now()), indent=2) + '\n')
            tmp.replace(status)
    print(f'Verified {out}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=(*BUDGET, 'offline'))
    parser.add_argument('--arm', required=True, choices=ARMS)
    parser.add_argument('--seed', type=int, choices=(191, 192, 193), help='Training only. Development uses 190.')
    parser.add_argument('--gpu', required=True, type=int, choices=range(2, 8))
    parser.add_argument('--root', required=True, type=Path, help='Absolute study output directory')
    parser.add_argument('--no-reward-trigger', action='store_true')
    parser.add_argument('--offline-reviewed', action='store_true')
    args = parser.parse_args()
    if not args.root.is_absolute():
        parser.error('--root must be absolute')
    args.root = args.root.resolve()
    if args.stage in ('record', 'offline') and args.arm != 'raw':
        parser.error('Use --arm raw for record and offline')
    if args.stage == 'train' and args.seed is None:
        parser.error('Training requires --seed 191, 192 or 193')
    if args.stage != 'train':
        args.seed = DEV
    run(args)


if __name__ == '__main__':
    main()
