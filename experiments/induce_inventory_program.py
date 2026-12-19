"""Induce and execute action-conditioned inventory edit programs from public examples.

Each action selects a learned tree. Nodes test generic observation predicates,
and leaves add one learned joint integer edit to the twelve inventory fields.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "concept_mapping/runs/induced_inventory_program_v1"


def encode(obs):
    # Decode the public observation schema. No action effects enter this function.
    view=obs[:,:1323].reshape(-1,7,9,21)
    inv=np.rint(10*obs[:,1323:1335]).astype(np.int16)
    direction=obs[:,1339:1343].argmax(axis=1)
    dy,dx=np.array([[0,-1],[0,1],[-1,0],[1,0]])[direction].T
    front=view[np.arange(len(obs)),3+dy,4+dx]
    ring=view[:,2:5,3:6].reshape(-1,9,21)[:,[0,1,2,3,5,6,7,8]].max(axis=1)
    flags, names=[],[]
    for label, matrix in (("slot",inv),("status",np.rint(10*obs[:,1335:1339]).astype(int))):
        for j,col in enumerate(matrix.T):
            for n in range(1,10):
                flags.append(col>=n)
                names.append(f"{label}[{j}] >= {n}")
    for label,matrix in (("front",front),("neighbor",ring),("asleep",obs[:,1344:1345])):
        for j,col in enumerate(matrix.T):
            flags.append(col>0)
            names.append(f"{label}[{j}]")
    return np.stack(flags,axis=1),names,inv


def fit_tree(x,y,depth=0):
    vectors, counts=np.unique(y,axis=0,return_counts=True)
    leaf={"add":vectors[counts.argmax()].tolist(),"support":len(y)}
    if len(counts)==1 or len(y)<4 or depth>=14:
        return leaf
    # Choose the predicate giving the largest drop in squared prediction error.
    # The leaf's joint mode ensures the program emits an edit seen in training.
    size=x.sum(axis=0)
    valid=(size>=2)&(len(y)-size>=2)
    if not valid.any():
        return leaf
    candidates=np.flatnonzero(valid)
    right=size[candidates,None]
    sums=x[:,candidates].T.astype(np.float64) @ y
    totals=y.sum(axis=0)
    gain=(sums**2/right+(totals-sums)**2/(len(y)-right)).sum(axis=1)-(totals**2).sum()/len(y)
    best=gain.argmax()
    if gain[best]<=1e-8:
        return leaf
    feature=int(candidates[best])
    mask=x[:,feature]
    return {"if":feature,"yes":fit_tree(x[mask],y[mask],depth+1),"no":fit_tree(x[~mask],y[~mask],depth+1)}


def execute(tree,x):
    result=np.empty((len(x),12),dtype=np.int16)
    def apply(node,rows):
        if len(rows)==0:
            return
        if "add" in node:
            result[rows]=node["add"]
        else:
            mask=x[rows,node["if"]]
            apply(node["yes"],rows[mask])
            apply(node["no"],rows[~mask])
    apply(tree,np.arange(len(x)))
    return result


def learn(data, actions):
    x,names,inv=encode(data['observations'])
    y=data['next_inventory']-inv[:,None,:]
    trees=[]
    for action in range(y.shape[1]):
        rows=np.arange(len(x)) if actions is None else np.flatnonzero(actions==action)
        trees.append(fit_tree(x[rows],y[rows,action]) if len(rows) else {"add":[0]*12,"support":0})
    return {"features":names,"trees":trees}


def score(program,data):
    x,names,inv=encode(data['observations'])
    assert names==program['features']
    predicted=np.stack([execute(tree,x) for tree in program['trees']],axis=1)
    actual=data['next_inventory']-inv[:,None,:]
    def edits(a,p):
        correct=int(((a==p)&(a!=0)).sum())
        truth,called=int((a!=0).sum()),int((p!=0).sum())
        return {"actual":truth,"predicted":called,"correct":correct,"edit_f1":2*correct/max(1,truth+called)}
    factual=np.eye(17,dtype=bool)[data['actions']]
    result={"factual":edits(actual[factual],predicted[factual]),"unchosen":edits(actual[~factual],predicted[~factual]),
            "all":edits(actual,predicted)}
    target=[]
    for j in range(12):
        # Ask which move obtains an item the player lacks. Abstain if none is predicted.
        elig=inv[:,j]==0
        truth=(actual[:,:,j]>0)&elig[:,None]
        scores=predicted[:,:,j]
        called=elig & (scores.max(axis=1)>0)
        choice=scores.argmax(axis=1)
        good=called & truth[np.arange(len(x)),choice]
        target.append(dict(slot=j,opportunities=int(truth.any(axis=1).sum()),recommendations=int(called.sum()),
                           correct_recommendations=int(good.sum())))
    result['first_acquisition_by_slot']=target
    return result


def main(out):
    train=np.load(out/'train.npz')
    models={}
    random_actions=np.random.default_rng(5031).integers(0,17,size=len(train['actions']))
    for name,actions in (('factual',train['actions']),('random_one',random_actions),('branched',None)):
        program=learn(train,actions)
        path=out/(name+'_program.json')
        path.write_text(json.dumps(program,separators=(',',':'))+'\n')
        models[name]=json.loads(path.read_text())
    # Baseline chooses the most frequent joint edit for each action on the branched set.
    _,names,inv=encode(train['observations'])
    baseline=[]
    for j in range(17):
        values,counts=np.unique(train['next_inventory'][:,j]-inv,axis=0,return_counts=True)
        baseline.append({"add":values[counts.argmax()].tolist()})
    models['action_only']={"features":names,"trees":baseline}
    test=np.load(out/'test.npz')
    assert not np.intersect1d(train['seeds'],test['seeds']).size
    result={"train_states":len(train['actions']),"test_states":len(test['actions']),
            "train_seeds":np.unique(train['seeds']).tolist(),"test_seeds":np.unique(test['seeds']).tolist(),
            "sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*') if p.suffix in ('.npz','.json') and p.name!='scores.json'},
            "methods":{name:score(model,test) for name,model in models.items()}}
    (out/'scores.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,s in result['methods'].items():
        print(name,s['unchosen'],[s['first_acquisition_by_slot'][j] for j in (4,8)],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    main(parser.parse_args().out)
