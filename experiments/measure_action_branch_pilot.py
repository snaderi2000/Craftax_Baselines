"""Measure full-game wins and action probabilities on paired held-out V2 worlds."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import orbax.checkpoint as ocp
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import Action
from concept_mapping.audit_v2_plant_replays import archive_fields
from evaluate_reward_shaped_ppo import jax, jnp
from fixed_world_seeds import read_world_seeds
from models.actor_critic_map_mlp import map_mlp_network
from symbolic_map_memory import with_map_memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--treatment', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    args = parser.parse_args()
    worlds = read_world_seeds(args.pilot/'heldout.json')
    paths = dict(parent=args.treatment/'evaluation_parent', branch=args.treatment/'evaluation_wallclock',
                 ordinary_same_updates=args.control/'evaluation_same_updates', ordinary_budget=args.control/'evaluation_wallclock')
    rows, params = {}, {}
    for name, path in paths.items():
        with (path/'episodes.csv').open() as f:
            rows[name] = list(csv.DictReader(f))
        assert [int(r['world_seed']) for r in rows[name]] == worlds
        checkpoint = Path(json.loads((path/'summary.json').read_text())['checkpoint'])
        params[name] = ocp.PyTreeCheckpointer().restore(str(checkpoint/'default'))['params']

    rng = np.random.default_rng(481211)
    def compare(data):
        report = dict(n=len(data['branch']), means={k:float(v.mean()) for k,v in data.items()})
        for ref in data.keys()-{'branch'}:
            delta = data['branch']-data[ref]
            samples = rng.choice(delta,(10000,len(delta)),replace=True).mean(axis=1)
            report['branch_minus_'+ref] = [float(delta.mean()), *np.quantile(samples,[.025,.975]).tolist()]
        return report

    totals = {}
    for metric in ('all_22', 'death_before_1000', 'eat_plant', 'collect_diamond'):
        def value(r):
            if metric == 'death_before_1000':
                return int(r['length'])<1000
            return r[metric] in ('True','1')
        totals[metric] = compare({k: np.array([float(value(r)) for r in records]) for k,records in rows.items()})
    cfg = json.loads((args.treatment/'inference_config.json').read_text())
    env = with_map_memory(make_craftax_env_from_name(cfg['ENV_NAME'],False), cfg)
    net = map_mlp_network(cfg)
    reset = jax.vmap(lambda k: env.reset(k, env.default_params))
    step = jax.vmap(lambda k,s,a: env.step(k,s,a,env.default_params))
    @jax.jit
    def probe(world_keys, streams):
        obs,state = reset(world_keys)
        n = len(world_keys)
        def tick(t, carry):
            obs,state,streams,done,found,snapshots = carry
            fields = archive_fields(obs, state.env_state)
            ready = ~done & fields['planted'] & fields['drink_ready']
            conditions = jnp.stack((ready & (fields['drink']<=3), ready & (fields['drink']>=7)), axis=1)
            take = conditions & ~found
            snapshots = jnp.where(take[...,None], obs[:,None,:], snapshots)
            split = jax.vmap(lambda k:jax.random.split(k,3))(streams)
            pi, _ = net.apply(params['parent'], obs)
            obs,state,_,d,_ = step(split[:,2],state,jax.vmap(jax.random.categorical)(split[:,1],pi.logits))
            return obs,state,split[:,0],done|d,found|take,snapshots
        _,_,_,_,found,snapshots = jax.lax.fori_loop(0,1000,tick,(obs,state,streams,jnp.zeros(n,bool),
            jnp.zeros((n,2),bool), jnp.zeros((n,2,obs.shape[-1]),obs.dtype)))
        probabilities = {k:net.apply(p,snapshots.reshape(2*n,-1))[0].probs[:,Action.DO.value].reshape(n,2)
                         for k,p in params.items()}
        return found, probabilities

    observed = []
    for start in range(0,len(worlds),64):
        ids = jnp.arange(start,start+64)
        stream_keys = jax.vmap(lambda i:jax.random.split(jax.random.fold_in(jax.random.PRNGKey(481209),i))[1])(ids)
        observed.append(jax.device_get(probe(jax.vmap(jax.random.PRNGKey)(jnp.array(worlds[start:start+64],jnp.uint32)),stream_keys)))
    found, probabilities = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs),*observed)
    for i, group in enumerate(('low_water','well_hydrated')):
        if found[:,i].any():
            totals[group+'_drink_probability'] = compare({k:v[found[:,i],i] for k,v in probabilities.items()})
    (args.pilot/'results.json').write_text(json.dumps(totals,indent=2)+'\n')
    print(json.dumps(totals,indent=2))


if __name__ == '__main__':
    main()
