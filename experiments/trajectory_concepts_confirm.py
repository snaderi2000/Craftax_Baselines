"""Confirm a frozen trajectory-concept checkpoint on a distinct, fixed panel of Craftax worlds."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments import trajectory_concepts_ppo as online
from experiments.trajectory_concepts_offline import load_worker
from flax import serialization
import jax
import jax.numpy as jnp
import numpy as np


def read(path):
    return json.loads(path.read_text())


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def resolve_asset(value, study):
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    for anchor in (ROOT, study):
        if (anchor / path).exists():
            return (anchor / path).resolve()
    raise FileNotFoundError(value)


def verified_worker(study, source, manifest, supplied):
    candidates = []
    if supplied:
        candidates.append(supplied)
    for k in ('worker_path', 'worker'):
        if isinstance(manifest.get(k), str):
            candidates.append(resolve_asset(manifest[k], study))
    for base in (source, source.parent, study):
        for name in ('worker.npz', 'control_worker.npz'):
            candidates.extend([base / 'offline' / name, base / name])
    for path in dict.fromkeys(p.resolve() for p in candidates):
        if path.is_file() and digest(path) == manifest['worker_sha256']:
            return path
    raise FileNotFoundError(f"No worker file matches frozen source digest {manifest['worker_sha256']}")


def panel_from_file(path, count):
    data = read(path)
    ids = data['world_seeds'] if isinstance(data, dict) else data
    if not isinstance(ids, list) or len(ids) < count:
        raise ValueError(f'Need {count} distinct map seeds in {path}')
    if any(type(x) is not int or not 0 <= x < 2**32 for x in ids):
        raise ValueError(f'World IDs must be unsigned 32-bit integers in {path}')
    if len(set(ids)) != len(ids):
        raise ValueError(f'Duplicate world IDs in {path}')
    return np.asarray(ids[:count], np.uint32)


def check_new_worlds(panel, preset, study):
    relevant = {**online.DEFAULTS, **preset['online']}
    if relevant['world_seeds_file']:
        relevant['world_seeds_file'] = str(resolve_asset(relevant['world_seeds_file'], study))
    old = online.world_panel(relevant)
    opts = preset.get('commands', {})
    if opts:
        if opts.get('world_seeds_file'):
            command_ids = panel_from_file(resolve_asset(opts['world_seeds_file'], study), opts['worlds'])
        else:
            command_ids = np.random.default_rng(opts['seed']).integers(
                0, 2**32, opts['worlds'], dtype=np.uint32)
        old = np.concatenate((old, command_ids))
    overlap = np.intersect1d(panel, old)
    if len(overlap):
        raise ValueError(f'Confirmation overlaps original evaluation or command worlds: {overlap[:8].tolist()}')


def run(args):
    study, out = args.study.resolve(), args.out.resolve()
    source = (study / args.source).resolve()
    if source == out or source in out.parents:
        raise ValueError('Confirmation outputs must be outside the frozen source directory')
    preset = read(study / 'preset.json')
    pdefault, ckdefault = online.parent_paths()
    config_path = resolve_asset(preset.get('parent_config', pdefault), study)
    parent_checkpoint = resolve_asset(preset.get('parent_checkpoint', ckdefault), study)
    config = {**online.DEFAULTS, **preset['online']}
    is_parent = args.source == 'parent'
    kind, actual, train_seed = 'parent', 0, 0
    worker_path = None
    model_path = None
    if is_parent:
        if args.target_step != 0:
            raise ValueError('The frozen parent has zero additional training steps')
    else:
        run_manifest = read(source / 'run.json')
        kind = run_manifest['kind']
        if kind not in ('manager', 'flat'):
            raise ValueError(f'Unsupported trained policy kind {kind}')
        config.update(run_manifest['settings'])
        parent_checkpoint = resolve_asset(run_manifest['parent_checkpoint'], study)
        train_seed = int(run_manifest['seed'])
        milestone = read(source / 'evaluation' / str(args.target_step) / 'summary.json')
        if milestone['target_steps'] != args.target_step:
            raise ValueError('Milestone metadata disagrees with requested checkpoint')
        actual = int(milestone['actual_steps'])
        if actual != int(milestone['training_steps']) or actual < args.target_step:
            raise ValueError('Invalid actual interaction count in source milestone')
        model_path = source / 'checkpoints' / f'{actual}.msgpack'
        if kind == 'manager':
            worker_path = verified_worker(study, source, run_manifest, args.worker)
    if kind != 'manager' and args.residual_scale != 1:
        raise ValueError('Residual scale comparisons apply to goal workers. Use scale 1 for flat PPO or parent.')
    horizon = 1 if kind == 'flat' else config['segment_length']
    if not 0 < args.eval_max_steps <= 10000 or args.eval_max_steps % horizon:
        raise ValueError(f'Choose an evaluation cap divisible by {horizon} in 1..10,000')
    config.update(residual_scale=args.residual_scale, eval_seed=args.eval_seed, eval_batch=args.eval_batch,
                  eval_max_steps=args.eval_max_steps, eval_worlds=args.worlds)
    panel = panel_from_file(args.worlds_file, args.worlds)
    check_new_worlds(panel, preset, study)
    payload = parent_checkpoint / 'default' if (parent_checkpoint / 'default').is_dir() else parent_checkpoint
    files = {str(path.relative_to(payload)): digest(path) for path in sorted(payload.rglob('*')) if path.is_file()}
    if not files:
        raise ValueError(f'Parent checkpoint contains no payload: {payload}')
    provenance = dict(source=str(source), kind=kind, nominal_step=args.target_step, actual_step=actual,
                      manager_checkpoint=str(model_path) if model_path else None,
                      manager_sha256=digest(model_path) if model_path else None,
                      worker_path=str(worker_path) if worker_path else None,
                      worker_sha256=digest(worker_path) if worker_path else None, parent_checkpoint=str(parent_checkpoint),
                      parent_files_sha256=files, parent_config_sha256=digest(config_path),
                      source_run_sha256=digest(source/'run.json') if not is_parent else None,
                      source_eval_sha256=digest(source/'evaluation'/str(args.target_step)/'summary.json') if not is_parent else None,
                      evaluator_sha256=digest(Path(__file__)), training_implementation_sha256=digest(Path(online.__file__)),
                      worker_implementation_sha256=digest(ROOT/'experiments/trajectory_concepts_offline.py'),
                      study=str(study), study_preset_sha256=digest(study/'preset.json'), residual_scale=args.residual_scale,
                      panel_path=str(args.worlds_file.resolve()), panel_sha256=digest(args.worlds_file),
                      evaluated_ids_sha256=hashlib.sha256(panel.astype('<u4').tobytes()).hexdigest(),
                      eval_seed=args.eval_seed, worlds=args.worlds, eval_batch=args.eval_batch,
                      eval_max_steps=args.eval_max_steps, regular_resets=True)
    manifest_path = out/'provenance.json'
    if manifest_path.exists():
        if read(manifest_path) != provenance:
            raise ValueError(f'Configuration conflicts with immutable confirmation provenance in {out}')
    elif any((out/name).exists() for name in ('summary.json', 'episodes.csv', 'progress.json')):
        raise ValueError(f'Existing confirmation files lack provenance in {out}')
    else:
        online.write_json(manifest_path, provenance)
    trail = online.FrozenTrail(config_path)
    if not is_parent and trail.config != run_manifest['parent_config']:
        raise ValueError('Parent configuration differs from the model training manifest')
    head = online.Head(config['width'])
    params = head.init(jax.random.PRNGKey(train_seed), jnp.zeros((1, trail.config['LAYER_SIZE']+85)))
    if model_path:
        opt, _ = online.make_update(head, config, kind == 'flat')
        params, _ = serialization.from_bytes((params, opt.init(params)), model_path.read_bytes())
    parent = trail.load(parent_checkpoint)
    worker = load_worker(worker_path) if worker_path else {}
    sim = online.Simulator(trail, head, config, kind)
    runner = jax.jit(lambda p, w, m, worlds: sim.episode_batch(p, w, m, worlds, args.eval_seed, args.eval_max_steps))
    result = online.evaluate(out, runner, parent, worker, params, panel, config, actual, args.target_step)
    with (out/'episodes.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    if [int(r['world_seed']) for r in rows] != panel.tolist() or result['worlds'] != len(rows):
        raise RuntimeError('Evaluation did not produce one ordered trial for every requested world')
    if result['actual_steps'] != actual or result['target_steps'] != args.target_step:
        raise RuntimeError('Evaluation step disagrees with frozen checkpoint')
    achievements = result['achievement_counts']
    if len(achievements) != 22:
        raise RuntimeError('Incomplete achievement fields')
    if any(sum(int(r[k]) for r in rows) != v for k, v in achievements.items()):
        raise RuntimeError('Episode records disagree with achievement totals')
    if any(int(r['all_22']) != int(all(int(r[k]) for k in achievements)) for r in rows):
        raise RuntimeError('Episode all-22 flags disagree with recorded achievements')
    if int(result['all_22']) != sum(int(r['all_22']) for r in rows):
        raise RuntimeError('Episode all-22 totals do not match summary')
    if any(int(r['length']) > args.eval_max_steps or int(r['length']) < 1 or
           (not int(r['terminal']) and int(r['length']) != args.eval_max_steps) for r in rows):
        raise RuntimeError('Episode ended outside the requested cap')
    if args.eval_max_steps == 10000 and not all(int(r['terminal']) for r in rows):
        raise RuntimeError('Full-game confirmation requires naturally terminated episodes')
    verified = dict(worlds=len(rows), all_22=result['all_22'], eval_max_steps=args.eval_max_steps,
                    full_episodes=result['terminal'], matched_panel=True,
                    episodes_sha256=digest(out/'episodes.csv'), summary_sha256=digest(out/'summary.json'))
    verified_path = out/'verified.json'
    if verified_path.exists() and read(verified_path) != verified:
        raise RuntimeError('Previously verified confirmation artifacts have changed')
    online.write_json(verified_path, verified)
    print(json.dumps(verified), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', required=True, type=Path)
    p.add_argument('--source', required=True)
    p.add_argument('--target-step', required=True, type=int)
    p.add_argument('--residual-scale', type=float, default=1.)
    p.add_argument('--worlds-file', type=Path, required=True)
    p.add_argument('--worlds', type=int, required=True)
    p.add_argument('--eval-seed', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--eval-batch', type=int, default=128)
    p.add_argument('--eval-max-steps', type=int, default=10000)
    p.add_argument('--worker', type=Path, help='Optional worker path checked against the frozen run digest')
    args = p.parse_args()
    if args.worlds < 1 or args.eval_batch < 1 or args.target_step < 0 or not np.isfinite(args.residual_scale) or args.residual_scale < 0:
        p.error('Use positive world and batch counts and a nonnegative target step and scale')
    if os.environ.get('TRAJECTORY_REQUIRE_GPU') == '1' and jax.default_backend() != 'gpu':
        raise RuntimeError('Requested GPU confirmation without a GPU backend')
    if not 0 <= args.eval_seed < 2**32:
        p.error('The action/dynamics seed must fit in uint32')
    source_dir = (args.study.resolve() / args.source).resolve()
    if args.out.resolve() == source_dir or source_dir in args.out.resolve().parents:
        p.error('Confirmation outputs must be outside the frozen source directory')
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out/'.confirmation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)
