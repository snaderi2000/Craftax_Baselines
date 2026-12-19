"""Compare equal-step long-run adapters and audit their rules after training."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import json
from pathlib import Path
import sys
import time

import numpy as np

from run_concepts16_overnight import PARENT, ROOT, STUDY, TRAINER, device, read, run_cmd, write_json
from cap_reward_shaped_runs import checkpoints
from run_reward_shaped_architectures import checkpoint_ready


def arm_snapshot(directory, expected_mode, step):
    job = directory if (directory/'inference_config.json').exists() else directory/'gru'
    config = read(job/'inference_config.json')
    if config.get('SRU_CONCEPT_MODE') != expected_mode or config.get('SRU_CONCEPT_ABLATION', 'none') != 'none':
        raise ValueError(f'Unexpected {expected_mode} inference config in {job}')
    progress = read(job/'progress.json')
    manifest = read(job/'run_manifest.json')
    available = checkpoints(manifest.get('checkpoint_roots', []) + [progress['local_run']])
    if progress.get('final_checkpoint'):
        final = Path(progress['final_checkpoint'])
        if checkpoint_ready(final):
            available[int(final.name)] = final
    if step not in available:
        raise FileNotFoundError(f'{job}: no complete checkpoint at requested step {step}')
    ckpt = available[step].resolve()
    if int(ckpt.name) != step:
        raise ValueError(f'Unexpected checkpoint label at {ckpt}')
    return job, config, ckpt


def read_records(path, seeds):
    with (path/'episodes.csv').open() as handle:
        rows = list(csv.DictReader(handle))
    by_world = {int(r['world_seed']):r for r in rows}
    if len(rows) != len(seeds) or set(by_world) != set(seeds) or any(int(r['attempt']) != 0 for r in rows):
        raise ValueError(f'Episode rows disagree with the requested world panel at {path}')
    return [by_world[s] for s in seeds]


def cached(path, ckpt, seeds, eval_seed):
    if not (path/'summary.json').is_file() or not (path/'episodes.csv').is_file():
        return False
    s = read(path/'summary.json')
    if (Path(s['checkpoint']).resolve() != ckpt or s['evaluation_seed'] != eval_seed or
            s['temperature'] != 1 or s['trials_per_world'] != 1 or s['episodes'] != len(seeds)):
        return False
    try:
        read_records(path, seeds)
    except ValueError:
        return False
    return True


def evaluate(label, cfg, ckpt, gpu, args, panel, candidates=()):
    folder = args.out/label
    folder.mkdir(exist_ok=True)
    # Completed attempts are immutable. A retry after a partial write gets a new directory.
    for path in [*candidates, *sorted(folder.glob('attempt-*'), reverse=True)]:
        if cached(path, ckpt, panel, args.seed):
            return path
    config = folder/'config.json'
    write_json(config, cfg)
    output = folder/f'attempt-{time.time_ns()}'
    with device(gpu) as env:
        run_cmd([TRAINER/'evaluate_reward_shaped_ppo.py','--checkpoint',ckpt,'--config-json',config,
                 '--out',output,'--seed',args.seed,'--batch',64,'--world-seeds-file',args.worlds,'--temperature',1],
                folder/'evaluation.log',env)
    if not cached(output,ckpt,panel,args.seed):
        raise RuntimeError(f'{label} evaluation failed validation')
    return output


def independent_audit(job, ckpt, args, panel):
    config = job/'inference_config.json'
    rng = np.random.default_rng(16487139)
    excluded = set(panel)
    audit_seeds = []
    while len(audit_seeds) < 32:
        seed = int(rng.integers(0, 2**32, dtype=np.uint32))
        if seed not in excluded:
            audit_seeds.append(seed)
            excluded.add(seed)
    worlds = args.out/'audit_worlds.json'
    write_json(worlds, {'world_seeds':audit_seeds})
    output = args.out/'concept_audit.json'
    if output.is_file():
        prior = read(output)
        if prior.get('worlds') != audit_seeds or Path(prior['checkpoint']).resolve()!=ckpt:
            raise RuntimeError(f'Existing audit belongs to a different experiment in {args.out}')
    else:
        pilot_checkpoint = Path(read(job/'progress.json')['resumed_from'])
        pilot_config = read(pilot_checkpoint.parent.parent/'study_config.json')
        with device(args.gpus[3]) as env:
            run_cmd([ROOT/'experiments/audit_concepts16.py','--checkpoint',ckpt,'--config-json',config,
                     '--world-seeds-file',worlds,'--out',output,'--worlds',32,
                     '--initialization-seed',pilot_config['SEED']],args.out/'audit.log',env)
    audit = read(output)
    if audit['factual_decisions'] <= 0 or len(audit['base_concept_rates']) != 16 or len(audit['rulebook']['decisions'])!=8:
        raise RuntimeError('Incomplete post-hoc rule audit')
    write_json(args.out/'rulebook.json',audit['rulebook'])


def compare(paths, seeds):
    rows = {name:read_records(path,seeds) for name,path in paths.items()}
    for parent, ablated in zip(rows['parent'],rows['residual_off']):
        if parent != ablated:
            raise RuntimeError(f"Residual-off disagrees with frozen parent on world {parent['world_seed']}")
    def hits(label,metric):
        return np.array([r[metric] in ('1','true','True') for r in rows[label]],dtype=np.int8)
    metrics = ('all_22','collect_diamond','eat_plant','nonlava_death','lava','timeout')
    counts = {a:{m:int(hits(a,m).sum()) for m in metrics} for a in rows}
    rng = np.random.default_rng(1428)
    intervals = {}
    for comp in ('dense','parent','derived_off'):
        d = hits('rules','all_22') - hits(comp,'all_22')
        samples = rng.choice(d,(4000,len(d))).mean(1)
        intervals[comp] = dict(gain_points=float(100*d.mean()),
            ci95_points=(100*np.quantile(samples,[.025,.975])).tolist(),
            rules_only=int((d==1).sum()),other_only=int((d==-1).sum()))
    return dict(counts=counts,paired_rules_minus_other=intervals,residual_off_exact_parent_worlds=len(seeds))


def report(args):
    if len(args.gpus)!=4 or len(set(args.gpus))!=4:
        raise ValueError('Supply four distinct GPUs for the independent post-training checks')
    seeds=read(args.worlds)['world_seeds']
    if len(seeds)!=2048 or len(set(seeds))!=2048:
        raise ValueError('Expected 2,048 unique evaluation worlds')
    args.out.mkdir(parents=True,exist_ok=True)
    arms = {mode:arm_snapshot(path,mode,args.checkpoint_step)
            for mode,path in [('rules',args.rules_dir),('dense',args.dense_dir)]}
    training_seed = arms['rules'][1]['SEED']
    if arms['dense'][1]['SEED']!=training_seed:
        raise ValueError('Training seeds differ')
    rules, cfg, rules_checkpoint = arms['rules']
    parent_ckpt = Path(read(PARENT/'progress.json')['final_checkpoint']).resolve()
    args.worlds=args.worlds.resolve()
    with (args.out/'report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        status=args.out/'report_status.json'
        write_json(status,dict(stage='evaluating',matched_step=args.checkpoint_step,training_seed=training_seed))
        try:
            with ThreadPoolExecutor(max_workers=6) as pool:
                jobs={}
                for i,(mode,(job,config,ckpt)) in enumerate(arms.items()):
                    candidates=sorted(job.glob('evaluation_*'))
                    candidates=[p for p in candidates if p.is_dir()]
                    jobs[mode]=pool.submit(evaluate,mode,config,ckpt,args.gpus[i],args,seeds,candidates)
                jobs['parent']=pool.submit(evaluate,'parent',read(PARENT/'inference_config.json'),parent_ckpt,
                                           args.gpus[0],args,seeds,[args.study/'parent'])
                for i,mode in enumerate(('derived_off','residual_off'),2):
                    jobs[mode]=pool.submit(evaluate,mode,dict(cfg,SRU_CONCEPT_ABLATION=mode),
                                           rules_checkpoint,args.gpus[i],args,seeds)
                audit=pool.submit(independent_audit,rules,rules_checkpoint,args,seeds)
                paths={name:f.result() for name,f in jobs.items()}
                audit.result()
            summary=compare(paths,seeds)
            summary.update(training_seed=training_seed,evaluation_seed=args.seed,worlds=len(seeds),
                           absolute_training_steps=args.checkpoint_step,
                           rule_checkpoint=str(rules_checkpoint),dense_checkpoint=str(arms['dense'][2]),
                           parent_checkpoint=str(parent_ckpt),evidence={k:str(v) for k,v in paths.items()})
            write_json(args.out/'comparison.json',summary)
            write_json(status,dict(stage='complete',report=str(args.out/'comparison.json')))
        except Exception as exc:
            write_json(status,dict(stage='failed',error=str(exc)))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,default=STUDY)
    p.add_argument('--rules-dir',type=Path,required=True)
    p.add_argument('--dense-dir',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--worlds',type=Path,required=True)
    p.add_argument('--seed',type=int,required=True,help='Evaluation action and dynamics seed')
    p.add_argument('--gpus',type=lambda s:[int(g) for g in s.split(',')],required=True)
    p.add_argument('--checkpoint-step',type=int,required=True)
    report(p.parse_args())
