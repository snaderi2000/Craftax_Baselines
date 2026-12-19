"""Summarize only complete, like-for-like frozen comparisons. No GPU needed."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean
from study import read, check, verify_training

MAIN = ('raw','protected','chain','random','disagreement')
PAIRS = [('protected','raw'),('chain','protected'),('random','chain'),('disagreement','random')]


def paired(a,b):
    check(a.keys()==b.keys() and a,'Different or missing evaluation worlds')
    gains=sum(a[k] and not b[k] for k in a)
    losses=sum(b[k] and not a[k] for k in a)
    return dict(gains=gains,losses=losses,delta_pp=100*(gains-losses)/len(a))


def report(root,reward_trigger=True):
    suffix='' if reward_trigger else '-no-reward'
    result={}
    source=None
    for seed in (191,192,193):
        arms={}
        wins={}
        for arm in MAIN:
            folder=root/'train'/f'seed-{seed}'/(arm+suffix)
            status=read(folder.with_suffix('.status.json'))
            check(status['status']=='verified' and status['stage']=='train' and
                  status['arm']==arm and status['seed']==seed and status['reward_trigger']==reward_trigger,
                  f'Unverified run {folder}')
            if source is None:
                source=status['source_sha256']
            check(source==status['source_sha256'],'Mixed code revisions')
            verify_training(folder,'train',arm,seed,reward_trigger)
            with (folder/'final_eval'/'episodes.csv').open() as f:
                rows=list(csv.DictReader(f))
            check(all(r['all_22'] in ('True','False') for r in rows),'Nonbinary outcomes')
            wins[arm]={int(r['episode']): r['all_22']=='True' for r in rows}
            check(set(wins[arm])==set(range(1024)),'Invalid world IDs')
            n=sum(wins[arm].values())
            summary=read(folder/'final_eval'/'summary.json')
            check(abs(100*n/1024-summary['all_22_success_pct'])<1e-6,'Win count mismatch')
            with (folder/'history.jsonl').open() as f:
                history=[json.loads(line) for line in f]
            arms[arm]=dict(wins=n,episodes=1024,pct=100*n/1024,elapsed_s=history[-1]['elapsed'],
                           probes=sum(x.get('probe_count',0) for x in history),
                           reserved_rows=sum(x.get('reserved_rows',0) for x in history))
        result[str(seed)]=dict(arms=arms,comparisons={
            f'{a}_vs_{b}':paired(wins[a],wins[b]) for a,b in PAIRS})
    contrasts={name:mean(s['comparisons'][name]['delta_pp'] for s in result.values())
               for name in result['191']['comparisons']}
    return dict(source=source,reward_trigger=reward_trigger,seeds=result,mean_delta_pp=contrasts)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--no-reward-trigger',action='store_true')
    args=parser.parse_args()
    print(json.dumps(report(args.root.resolve(),not args.no_reward_trigger),indent=2,allow_nan=False))
