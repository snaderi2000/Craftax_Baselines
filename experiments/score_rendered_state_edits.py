"""Audit a frozen program by rendering its independently predicted raw states."""
import json
from pathlib import Path
import sys

import jax
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from craftax.craftax_env import make_craftax_env_from_name
from experiments.fit_state_edit_program import OUT, read, counts
from models.induced_state_edits import StateEditProgram


def main():
    env=make_craftax_env_from_name('Craftax-Classic-Symbolic-v1',False)
    _,schema=jax.eval_shape(lambda k:env.reset(k,env.default_params),jax.random.PRNGKey(0))
    fields,treedef=jax.tree_util.tree_flatten_with_path(schema)
    names=['/'.join(q.name for q in path) for path,_ in fields]
    render=jax.jit(jax.vmap(env.get_obs))
    def observe(state):
        parts=[]
        length=len(state[names[0]])
        for start in range(0,length,128):
            ind=np.minimum(np.arange(start,start+128),length-1)
            raw=treedef.unflatten([state[k][ind] for k in names])
            parts.append(np.asarray(render(raw))[:min(128,length-start)])
        return np.concatenate(parts)
    models={str(n):StateEditProgram(json.loads((OUT/f'program_{n}_worlds.json').read_text())) for n in (1,12)}
    report={}
    for f in sorted((OUT/'episodes/test').glob('*.npz')):
        old,actions,new=read([f])
        p=OUT.parent/'observable_world_model_v2/confirmation_replays'/f'seed_{f.stem}.npz'
        with np.load(p) as trace:
            obs=trace['obs'][:,:1345]
        np.testing.assert_array_equal(observe(new),obs[1:])
        for name in ('copy','1','12'):
            out=obs[:-1] if name=='copy' else observe(models[name].predict_batch(old,actions))
            totals=report.setdefault(name,dict(steps=0,exact=0,true_edits=0,predicted_edits=0,correct_edits=0))
            totals['steps']+=len(actions)
            for k,value in counts(obs[:-1],obs[1:],out).items():
                totals[k]+=value
    for r in report.values():
        r['edit_f1']=2*r['correct_edits']/max(1,r['predicted_edits']+r['true_edits'])
    (OUT/'public_scores.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report)

if __name__=='__main__':
    main()
