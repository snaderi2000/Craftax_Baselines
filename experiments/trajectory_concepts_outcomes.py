"""Compare command discovery with and without actions in the trajectory descriptor."""
import argparse
import csv
import fcntl
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np

from experiments.trajectory_concepts_report import atomic, difference
from experiments.trajectory_concepts_study import command, read, run_child, save, utc


PANEL_SEED = 118592041
GOOD = {'raised drink meter', 'raised food meter', 'gained wood', 'gained stone', 'gained coal',
        'gained iron', 'gained diamond', 'gained a pickaxe', 'gained a sword', 'earned an achievement',
        'first planted', 'first ate a plant'}
BAD = {'lost health','episode ended'}
ARMS = ('original','effects')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def private_offline(study):
    source = study/'source/trajectory_concepts_offline.py'
    expected = read(study/'launch.json')['source_sha256']['experiments/trajectory_concepts_offline.py']
    if digest(source) != expected:
        raise ValueError('Primary offline source snapshot differs from its launch fingerprint')
    spec = importlib.util.spec_from_file_location('_archive_worker_for_effects_only',source)
    offline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(offline)
    scale = offline._scaled
    # Preserve the archive and true action frequencies for worker supervision and inspection.
    # Zero the indicated coordinates only in the vectors used for clustering and distances.
    mask = np.tile(np.r_[np.zeros(offline.N_ACTIONS),np.ones(offline.OBS_SUMMARY)],
                   offline.PHASES).astype(np.float32)
    def effects_scale(xp, encoder, descriptors):
        return scale(xp,encoder,descriptors) * xp.asarray(mask)
    offline._scaled = effects_scale
    write = offline._write_json
    def write_manifest(path, content):
        if path.name == 'manifest.json':
            content = dict(content, descriptor='Four changes in 21 local tile/entity fractions and 22 visible player attributes, measured over four ordered five-step phases.',
                           codebook_variant='effects_only', primary_offline_sha256=expected,
                           removed_coordinates=int((mask==0).sum()), retained_coordinates=int(mask.sum()),
                           action_supervision='The worker predicts factual primitive actions from current observations and a retrospectively assigned code. Actions are masked only when assigning trajectory codes.')
        write(path,content)
    offline._write_json = write_manifest
    return offline, mask


def fit(study, target, smoke):
    source = read(study/'offline/manifest.json')['args'].copy()
    source.update(out=str(target),device='cpu')
    if smoke:
        source.update(max_worlds=12,epochs=1,batch_size=8,frames_per_clip=2)
    offline, mask = private_offline(study)
    if not (target/'metrics.json').exists():
        sys.argv = [sys.argv[0], *[token for k,v in source.items()
                                   for token in ('--'+k.replace('_','-'),str(v))]]
        offline.main()
    from experiments import trajectory_concepts_offline as normal
    import jax
    import jax.numpy as jnp
    enc = normal.load_encoder(target/'encoder.npz')
    if not np.isfinite(enc['centers']).all() or not (enc['centers'][:,mask==0] == 0).all():
        raise ValueError('Action components must be zero for every exported center')
    baseline = read(study/'offline/manifest.json')
    manifest = read(target/'manifest.json')
    if manifest['args'] != source or manifest.get('codebook_variant') != 'effects_only':
        raise ValueError('Existing discovery artifacts belong to another fit')
    if not smoke and (manifest['worlds'] != baseline['worlds'] or manifest['clips_per_split'] != baseline['clips_per_split']):
        raise ValueError('The primary archive split and clip selection must match exactly')
    if not smoke:
        with np.load(study/'offline/clip_codes.npz') as a, np.load(target/'clip_codes.npz') as b:
            for key in ('episode','start','split'):
                if not np.array_equal(a[key],b[key]):
                    raise ValueError(f'Archive row mismatch in {key}')
    with np.load(target/'example_clips.npz',allow_pickle=False) as clips:
        obs = np.concatenate((np.unpackbits(clips['local_bits'],axis=-1,count=1323),
                              clips['local_stats']),axis=-1)
        acts, codes = clips['actions'], clips['codes']
    classify = jax.jit(normal.encode_trajectory_jax)
    for active in (acts,np.zeros_like(acts),(acts.astype(np.int32)+7)%17):
        for inferred in (normal.encode_trajectory(enc,obs,active),np.asarray(classify(enc,jnp.asarray(obs),jnp.asarray(active)))):
            if not np.array_equal(inferred,codes):
                raise ValueError('Exported ordinary encoder changed code identity after replacing action inputs')
    for name in ('worker.npz','control_worker.npz'):
        normal.load_worker(target/name)
    save(target/'verified.json',{'tested_examples':len(codes),'numpy_and_jax_action_invariant':True,
                                 'archive_rows_matched':not smoke,'action_dimensions_removed':int((mask==0).sum()),
                                 'observed_change_dimensions':int(mask.sum())})


def panel(study,n):
    cfg = read(study/'preset.json')
    blocked = set(read(study/'worlds.json')['world_seeds'])
    c = cfg['commands']
    if c.get('world_seeds_file'):
        value = read(Path(c['world_seeds_file']))
        blocked.update((value['world_seeds'] if isinstance(value,dict) else value)[:c['worlds']])
    else:
        blocked.update(map(int,np.random.default_rng(c['seed']).integers(0,2**32,c['worlds'],dtype=np.uint32)))
    from experiments.trajectory_concepts_followup import panels
    blocked.update(panels(study,cfg))
    if (study/'followup/worlds.json').is_file():
        blocked.update(read(study/'followup/worlds.json')['world_seeds'])
    selected = []
    rng = np.random.default_rng(PANEL_SEED)
    while len(selected)<n:
        w = int(rng.integers(0,2**32,dtype=np.uint32))
        if w not in blocked:
            selected.append(w)
            blocked.add(w)
    return selected


def choose_drink(books):
    # Use only archive training worlds. Freeze one code per book before any causal trial.
    loaded = []
    for folder in books:
        with np.load(folder/'clip_codes.npz') as a:
            train = a['split']==0
            loaded.append({k:a[k][train] for k in ('episode','start','code')})
    records = []
    for book in loaded:
        starts = np.r_[0,np.flatnonzero(np.diff(book['episode']))+1,len(book['episode'])]
        records.append({int(book['episode'][i]):(book['start'][i:j],book['code'][i:j]) for i,j in zip(starts[:-1],starts[1:])})
    manifest = read(books[0]/'manifest.json')
    if manifest['stat_order'][14] != 'water':
        raise ValueError('Unexpected archived water meter coordinate')
    archive = Path(manifest['args']['archive'])
    with (archive/'episodes.csv').open() as f:
        filenames = {int(r['episode']):r['file'] for r in csv.DictReader(f)}
    total = np.zeros((2,16),int)
    wins = np.zeros_like(total)
    world_support = np.zeros_like(total)
    for w in sorted(records[0].keys() | records[1].keys()):
        with np.load(archive/filenames[w]) as sample:
            increments = np.r_[0,(np.diff(sample['local_stats'][:,14])>0).cumsum()]
        for i,book in enumerate(records):
            if w not in book:
                continue
            t, code = book[w]
            raised = increments[t+20] > increments[t]
            total[i] += np.bincount(code,minlength=16)
            wins[i] += np.bincount(code[raised],minlength=16)
            world_support[i,np.unique(code)] += 1
    chosen = {}
    for i,name in enumerate(ARMS):
        rates = np.divide(wins[i],total[i],out=np.zeros(16,float),where=total[i]>0)
        eligible = (total[i]>=50) & (world_support[i]>=5)
        code = int(np.argmax(np.where(eligible,rates,-np.inf))) if eligible.any() else None
        chosen[name] = {'code':code,'train_anchors_by_code':total[i].tolist(),'train_worlds_by_code':world_support[i].tolist(),
                        'train_drink_rate_by_code':rates.tolist()}
    return chosen


def categories(summary):
    counts = {'favorable_game_outcomes':0,'unfavorable_game_outcomes':0,'movement':0,'sightings':0,'other':0}
    for card in summary['cards']:
        if not card['replicated']:
            continue
        label = card['event']
        if label in GOOD or label in BAD:
            beneficial = (label in GOOD)==(card['direction']>0)
            key = 'favorable_game_outcomes' if beneficial else 'unfavorable_game_outcomes'
        elif label.startswith('reached '):
            key = 'movement'
        elif label.startswith('newly saw '):
            key = 'sightings'
        else:
            key = 'other'
        counts[key] += 1
    return counts


def hydration(out, choices):
    if any(choices[name]['code'] is None for name in ARMS):
        return None
    selected = {}
    for book in ARMS:
        code = choices[book]['code']
        ref = {}
        with (out/book/'command_branches.csv').open() as f:
            for row in csv.DictReader(f):
                c = int(row['command'])
                if row['split'] == 'validation' and c in (code,16):
                    key=(int(row['world']),int(row['tick']))
                    ref.setdefault(key,{})[c] = int(row['raised drink meter'])
        selected[book] = ref
    if set(selected['effects']) != set(selected['original']):
        raise ValueError('Causal hydration test must share every natural anchor')
    means = {}
    for key in sorted(selected['original']):
        base, alt = (selected[name][key] for name in ARMS)
        if base[16] != alt[16]:
            raise ValueError('Ordinary-policy branches differ across codebooks')
        means.setdefault(key[0],[]).append([base[choices['original']['code']],alt[choices['effects']['code']],base[16]])
    vals = np.asarray([np.mean(rows,axis=0) for rows in means.values()])
    return {'worlds':len(vals),'validation_anchors':len(selected['original']),
            'original_rate':float(vals[:,0].mean()),'effects_rate':float(vals[:,1].mean()),'parent_rate':float(vals[:,2].mean()),
            'effects_minus_original':difference(vals[:,1]-vals[:,0]),'effects_minus_parent':difference(vals[:,1]-vals[:,2]),
            'original_minus_parent':difference(vals[:,0]-vals[:,2])}


def report(out,stage,details=None):
    result = {'stage':stage,'books':{},'hydration':None}
    lines = ['# Action information in learned Craftax commands','',f'The comparison is {stage}.',
             '', 'The original encoder clusters four five-step summaries of actions and observed changes. '
             'The second encoder keeps the same changes in 21 tile/entity fractions and 22 player attributes. '
             'Both workers learn to predict recorded actions. Their command numbers are local to each independently fitted codebook.',
             '', '| Codebook | Confirmed favorable game outcomes | Adverse game outcomes | Movement | Sightings | Other |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    if (out/'spec.json').exists() and read(out/'spec.json')['smoke']:
        lines.insert(4,'This is a reduced CPU integration test. Its counts are unsuitable as study findings.\n')
    for arm in ARMS:
        path = out/arm/'command_effects.json'
        if path.is_file():
            s = read(path)
            cat = categories(s)
            result['books'][arm] = {'counts':cat,'verification_worlds':s['validation_worlds'],
                                    'replicated_cards':[c for c in s['cards'] if c['replicated']]}
            lines.append(f"| {arm} | "+' | '.join(map(str,cat.values()))+' |')
        else:
            lines.append(f'| {arm} | pending | — | — | — | — |')
    lines.extend(['','A card tests one effect per command on independent verification worlds, against ordinary play and the other commands. '
                  'Favorable game outcomes here mean a higher chance of raising food or drink, gaining resources, tools or achievements, or a lower chance of health loss or termination. '
                  'Seeing an object and moving in a direction are counted separately. These counts describe the cards that passed verification.'])
    if len(result['books']) == 2 and (out/'hydration_codes.json').exists():
        h = hydration(out,read(out/'hydration_codes.json'))
        result['hydration'] = h
        if h:
            d=h['effects_minus_original'];a,b=d['ci95']
            lines.extend(['','## Prespecified hydration comparison','',
                          f"Each book’s command was selected solely by archived training clips. In {h['worlds']} held-out worlds, the drink meter rose under the "
                          f"original command on {h['original_rate']:.2%} of starts and under the effects-only command on {h['effects_rate']:.2%}. "
                          f"The ordinary-policy rate was {h['parent_rate']:.2%}. The paired difference between books was {d['points']:+.2f} percentage points "
                          f"[{a:+.2f}, {b:+.2f}]. The interval resamples whole worlds."])
    if details:
        lines.extend(['',details])
    save(out/'results.json',result)
    atomic(out/'REPORT.md','\n'.join(lines)+'\n')
    save(out/'status.json',{'stage':stage,'time':utc(time.time()),'details':details})


def run(args):
    study,out = args.study.resolve(),args.out.resolve()
    if (out==study or out in study.parents or out==study/'offline' or (study/'offline') in out.parents):
        raise ValueError('Use a fresh, distinct output directory')
    if args.fit:
        fit(study,out,args.smoke)
        return
    out.mkdir(parents=True,exist_ok=True)
    with (out/'study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=read(study/'preset.json')
        worlds=4 if args.smoke else 256
        ids=panel(study,worlds)
        deps=read(study/'offline/manifest.json')
        spec=dict(study=str(study),smoke=args.smoke,panel=ids,anchor_times=[0] if args.smoke else cfg['commands']['anchor_times'],
                  horizon=20,selection='Even world indices for card selection and odd indices for verification.',
                  hydration='Per book select highest rate of any water-meter rise in a 20-step archive training clip, at least 50 clips and 5 worlds. Ties go to lowest code. Test on odd-index worlds only.',
                  original_worker_sha256=digest(study/'offline/worker.npz'),archive_split_seed=deps['args']['split_seed'],
                  excluded_worlds='Original full-game panel, original command panel, original followup reserved panel.')
        if (out/'spec.json').exists() and read(out/'spec.json')!=spec:
            raise ValueError('An incompatible experiment already uses this output directory')
        save(out/'spec.json',spec)
        save(out/'worlds.json',{'world_seeds':ids})
        books=[study/'offline',out/'offline']
        deadline=time.time()+900 if args.smoke else read(study/'launch.json')['deadline']
        try:
            if not (books[1]/'verified.json').exists():
                report(out,'fitting the effects-only codebook')
                task=command('outcomes','--study',study,'--out',books[1],'--cpu','--fit')
                if args.smoke:
                    task.append('--smoke')
                run_child(task,out/'fit.log',deadline)
            if not (out/'hydration_codes.json').is_file():
                report(out,'selecting the hydration commands from archived training worlds')
                if args.smoke:
                    # Full baseline's complete training split is unnecessary for an integration check.
                    save(out/'hydration_codes.json',{k:{'code':0,'smoke_placeholder':True} for k in ARMS})
                else:
                    save(out/'hydration_codes.json',choose_drink(books))
            for name,book in zip(ARMS,books):
                if not (out/name/'command_effects.json').is_file():
                    report(out,f'evaluating {name} commands')
                    task=command('commands','--worker',book/'worker.npz','--encoder',book/'encoder.npz',
                                 '--world-seeds-file',out/'worlds.json',
                                 '--worlds',worlds,'--batch',2 if args.smoke else cfg['commands']['batch'],
                                 '--seed',PANEL_SEED,'--horizon',20,'--anchor-times',','.join(map(str,spec['anchor_times'])),
                                 '--out',out/name)
                    run_child(task,out/f'{name}.log',deadline)
                s=read(out/name/'command_effects.json')
                if (s['world_ids_by_split']!={str(w):('validation' if i%2 else 'selection') for i,w in enumerate(ids)}
                    or Path(s['worker'])!=book/'worker.npz' or s['horizon']!=20):
                    raise ValueError(f'{name} causal report does not match the reserved experiment')
            report(out,'complete')
        except Exception as exc:
            report(out,'incomplete',str(exc))
            raise


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--cpu',action='store_true',required=True)
    p.add_argument('--smoke',action='store_true',help='Reduced archive and panel for implementation validation')
    p.add_argument('--fit',action='store_true',help=argparse.SUPPRESS)
    run(p.parse_args())
