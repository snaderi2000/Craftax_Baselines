"""Induce a shared state-edit program from complete transitions and score new worlds."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from models.induced_state_edits import StateEditProgram

OUT=ROOT/'concept_mapping/runs/induced_state_edits_v1'


def read(files):
    befores,afters={},{}
    actions=[]
    for path in files:
        with np.load(path) as archive:
            a=archive['actions']
            actions.append(a)
            for name in archive.files:
                if name=='actions':
                    continue
                series=archive[name]
                assert len(series)==len(a)+1
                befores.setdefault(name,[]).append(series[:-1])
                afters.setdefault(name,[]).append(series[1:])
    return ({k:np.concatenate(v) for k,v in befores.items()},np.concatenate(actions),
            {k:np.concatenate(v) for k,v in afters.items()})


def counts(current,expected,predicted):
    changed=expected!=current
    called=predicted!=current
    right=expected==predicted
    return dict(true_edits=int(changed.sum()),predicted_edits=int(called.sum()),
                correct_edits=int((changed & right).sum()),
                exact=int(right.reshape(len(current),-1).all(axis=1).sum()))


def summarize(truth,action,after,pred):
    out={'transitions':len(action),'fields':{}}
    matches={}
    for k,v in truth.items():
        assert pred[k].dtype==v.dtype and pred[k].shape==v.shape
        out['fields'][k]=counts(v,after[k],pred[k])
        matches[k]=(pred[k]==after[k]).reshape(len(action),-1).all(axis=1)
    for label,keys in [('whole_state',list(truth)),('excluding_rng',[k for k in truth if k!='state_rng']),
                       ('inventory',[k for k in truth if k.startswith('inventory/')])]:
        d={q:sum(out['fields'][k][q] for k in keys) for q in ('true_edits','predicted_edits','correct_edits')}
        d['exact']=int(np.logical_and.reduce([matches[k] for k in keys]).sum())
        d['edit_f1']=2*d['correct_edits']/max(1,d['true_edits']+d['predicted_edits'])
        out[label]=d
    return out


def main(out):
    folders=out/'episodes'
    train=sorted((folders/'train').glob('*.npz'))
    test=sorted((folders/'test').glob('*.npz'))
    assert len(train)==len(test)==12 and set(p.stem for p in train).isdisjoint(p.stem for p in test)
    models={}
    for n in (1,12):
        states,actions,successors=read(train[:n])
        m=StateEditProgram.fit(states,actions,successors)
        path=out/f'program_{n}_worlds.json'
        path.write_text(json.dumps(m.code,separators=(',',':'))+'\n')
        models[n]=StateEditProgram(json.loads(path.read_text()))
        print('fit',n,len(actions),len(m.code['instructions']),'instructions',flush=True)
        del states,actions,successors
    old,acts,new=read(test)
    results={'copy':summarize(old,acts,new,old)}
    for n,model in models.items():
        pred=model.predict_batch(old,acts)
        results[str(n)]=summarize(old,acts,new,pred)
        for i in (0,len(acts)-1):
            step=model.step({k:v[i] for k,v in old.items()},int(acts[i]))
            assert all(np.array_equal(step[k],v[i]) for k,v in pred.items())
    (out/'scores.json').write_text(json.dumps(results,indent=2)+'\n')
    for n,s in results.items():
        print(n,{k:s[k] for k in ('whole_state','excluding_rng','inventory')},flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    main(parser.parse_args().out)
