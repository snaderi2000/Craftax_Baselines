"""Measure use of the learned concept adapter on factual held-out policy histories."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TRAINER = ROOT/'concept_mapping/runs/wide_sru_concepts16_overnight/trainer'
sys.path.insert(0, str(TRAINER))

from craftax.craftax_classic.constants import Action, BlockType
from craftax.craftax_env import make_craftax_env_from_name
import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp

from concept_rules import ConceptAdapter, GRID_SIZE, RAW_SIZE, export_rulebook
from concepts16_bit_interventions import bit_interventions
from concepts16_semantics import audit_semantics
from evaluate_reward_shaped_ppo import select_policy_actions
from fixed_world_seeds import read_world_seeds
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from symbolic_motion_inputs import with_motion_inputs


def factual_rollout(params, cfg, seeds, rng_seed, steps, initialization_seed=None):
    env = with_motion_inputs(make_craftax_env_from_name(cfg['ENV_NAME'],False),cfg)
    mode = cfg['SRU_CONCEPT_MODE']
    net = ActorCriticRNN(17,cfg)
    adapter = ConceptAdapter(mode,17)
    batch = len(seeds)
    if initialization_seed is not None:
        # Recreate the original Flax PRNG path for just the returned encoder leaves.
        shape = env.observation_space(env.default_params).shape
        def initial_encoder(key):
            initial = net.init(key, initialize_recurrent_carry(1,cfg),
                               (jnp.zeros((1,1,*shape)),jnp.zeros((1,1),bool)))
            return initial['params']['concept_adapter']['concept_encoder']
        baseline = jax.jit(initial_encoder)(jax.random.PRNGKey(initialization_seed))
    def collect(weights, worlds):
        adapter_weights = {'params': weights['params']['concept_adapter']}
        reset_keys = jax.vmap(jax.random.PRNGKey)(worlds)
        obs, state = jax.vmap(env.reset,in_axes=(0,None))(reset_keys,env.default_params)
        keys = jax.vmap(lambda i:jax.random.fold_in(jax.random.PRNGKey(rng_seed),i))(jnp.arange(batch))
        keys = jax.vmap(lambda k:jax.random.split(k,2)[1])(keys)
        initial = (obs,state,keys,jnp.zeros(batch,bool),initialize_recurrent_carry(batch,cfg))
        def step(carry,_):
            obs,state,keys,finished,hidden = carry
            split = jax.vmap(lambda k:jax.random.split(k,3))(keys)
            hidden,pi,_,(features,parent_logits,_) = net.apply(
                weights,hidden,(obs[None],finished[None]),return_parent=True)
            features,parent_logits = features[0],parent_logits[0]
            logits = pi.logits[0]
            _,_,bits,derived,fires = adapter.apply(adapter_weights,features)
            delta,_,_,_,_ = adapter.apply(adapter_weights,features,ablation='derived_off')
            derived_off = jax.nn.softmax(parent_logits+delta)
            actions = select_policy_actions(logits,split[:,1],temperature=1.)
            grid = obs[:,:GRID_SIZE].reshape(batch,7,9,21)
            record = dict(active=~finished, action=actions.astype(jnp.uint8),
                          terrain=grid[...,:17].argmax(-1).astype(jnp.uint8),
                          entities=(grid[...,17:] @ jnp.array([1.,2.,4.,8.])).astype(jnp.uint8),
                          player=obs[:,GRID_SIZE:RAW_SIZE],
                          trail=obs[:,-63:].reshape(batch,7,9).astype(jnp.float16),
                          bits=bits.astype(bool),derived=derived.astype(bool),fires=fires.astype(bool),
                          parent=jax.nn.softmax(parent_logits),adapted=jax.nn.softmax(logits),
                          derived_off=derived_off, logits=logits)
            if initialization_seed is not None:
                reference = dict(adapter_weights['params'], concept_encoder=baseline)
                record['initial_bits'] = adapter.apply({'params':reference},features)[2].astype(bool)
            new_obs,new_state,_,done,_ = jax.vmap(env.step,in_axes=(0,0,0,None))(
                split[:,2],state,actions,env.default_params)
            return (new_obs,new_state,split[:,0],finished|done,hidden),record
        _,samples = jax.lax.scan(step,initial,None,length=steps)
        return samples
    return jax.device_get(jax.jit(collect)(params,jnp.array(seeds,dtype=jnp.uint32)))


def probability_metrics(full, other):
    tv = .5*np.abs(full-other).sum(-1)
    return dict(mean_total_variation=float(tv.mean()),p95_total_variation=float(np.quantile(tv,.95)),
                max_total_variation=float(tv.max()),fraction_argmax_changed=float(
                    (full.argmax(-1)!=other.argmax(-1)).mean()))


def probability_record(v):
    return np.round(np.asarray(v,dtype=float),6).tolist()


def summarize(samples, adapter_params, seeds, mode):
    semantics = audit_semantics(samples, seeds, initial_bits=samples.get('initial_bits'))
    active = samples['active']
    steps, lanes = np.where(active)
    s = {k:v[active] for k,v in samples.items() if k not in ('active','initial_bits')}
    report = dict(factual_decisions=len(steps), base_concept_rates=s['bits'].mean(0).tolist(),
                  semantics=semantics,
                  policy_vs_parent=probability_metrics(s['adapted'],s['parent']))
    if mode!='rules':
        return report
    book = export_rulebook(adapter_params)
    report['single_bit_interventions'] = bit_interventions(s, book)
    report.update(derived_concept_rates=s['derived'].mean(0).tolist(),
                  decision_rule_rates=s['fires'].mean(0).tolist(),
                  policy_vs_derived_off=probability_metrics(s['adapted'],s['derived_off']),
                  rulebook=book, decision_examples=[])
    def snapshot(i):
        return dict(world_seed=int(seeds[lanes[i]]),step=int(steps[i]),action=Action(int(s['action'][i])).name,
                    terrain=s['terrain'][i].tolist(),entities=s['entities'][i].tolist(),
                    observed_player=probability_record(s['player'][i]),trail=probability_record(s['trail'][i]),
                    concepts=s['bits'][i].astype(int).tolist(),derived=s['derived'][i].astype(int).tolist(),
                    parent_action_probabilities=probability_record(s['parent'][i]),
                    adapted_action_probabilities=probability_record(s['adapted'][i]),
                    derived_off_action_probabilities=probability_record(s['derived_off'][i]))
    facts = {**{f'C{i}':v for i,v in enumerate(s['bits'].T)},**{f'D{i}':v for i,v in enumerate(s['derived'].T)}}
    for j in np.argsort(-s['fires'].sum(0),kind='stable')[:4]:
        fired = np.flatnonzero(s['fires'][:,j])
        if not fired.size:
            continue
        clause = book['decisions'][j]
        literal_failures = []
        for term in dict.fromkeys(clause['when']):
            if term != 'TRUE':
                literal_failures.append(facts[term[4:]] if term.startswith('NOT ') else ~facts[term])
        misses = sum(literal_failures,np.zeros(len(steps),dtype=np.int16))
        if not np.array_equal(s['fires'][:,j], misses==0):
            raise ValueError('The exported clause disagrees with the deployed policy')
        # Subtract just this fired rule's own logit vote on the same factual input.
        removed_logits = s['logits'][fired] - np.asarray(adapter_params['action_votes']['kernel'][j])
        removed = np.exp(removed_logits-removed_logits.max(axis=-1,keepdims=True))
        removed /= removed.sum(-1,keepdims=True)
        tv = .5*np.abs(s['adapted'][fired]-removed).sum(-1)
        exemplar = int(fired[tv.argmax()])
        example = dict(rule=int(j),firings=len(fired),rule_removal_mean_tv_when_fired=float(tv.mean()),
                       rule_removal_max_tv_when_fired=float(tv.max()),firing=snapshot(exemplar),
                       firing_rule_off_action_probabilities=probability_record(removed[tv.argmax()]))
        almost = np.flatnonzero(misses==1)
        if almost.size:
            # Select the one-literal near miss nearest the firing state in concept space.
            distance = ((s['bits'][almost]!=s['bits'][exemplar]).sum(-1) +
                        (s['derived'][almost]!=s['derived'][exemplar]).sum(-1))
            example['one_literal_near_miss'] = snapshot(int(almost[distance.argmin()]))
        report['decision_examples'].append(example)
    report['field_legend'] = dict(terrain_ids={t.value:t.name for t in BlockType},
                                  entity_bit_values={'zombie':1,'cow':2,'skeleton':4,'arrow':8},
                                  action_ids={a.value:a.name for a in Action},
                                  player_order=['wood','stone','coal','iron','diamond','sapling','wood_pickaxe',
                                                'stone_pickaxe','iron_pickaxe','wood_sword','stone_sword','iron_sword',
                                                'health','food','drink','energy','facing_left','facing_right',
                                                'facing_up','facing_down','light_level','sleeping'],
                                  player_scale='First 16 renderer features are divided by ten.',
                                  examples='Highest single-rule action-distribution change among fired states; near misses fail one distinct literal.')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--config-json',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True,help='Output JSON file')
    parser.add_argument('--world-seeds-file',type=Path,required=True)
    parser.add_argument('--worlds',type=int,default=32)
    parser.add_argument('--max-steps',type=int,default=2048)
    parser.add_argument('--seed',type=int,default=291126)
    parser.add_argument('--initialization-seed',type=int,
                        help='Seed at original concept-adapter creation, before any continuation.')
    args = parser.parse_args()
    seeds = read_world_seeds(args.world_seeds_file)
    if not 0<args.worlds<=len(seeds) or args.max_steps<=0:
        parser.error('Choose positive step and world counts within the supplied world bank')
    seeds = seeds[:args.worlds]
    cfg = {k.upper():v for k,v in json.loads(args.config_json.read_text()).items()}
    cfg.update(DATA_PARALLEL_DEVICES=1, SRU_CONCEPT_ABLATION='none')
    payload = args.checkpoint/'default' if (args.checkpoint/'default').is_dir() else args.checkpoint
    weights = ocp.PyTreeCheckpointer().restore(str(payload.resolve()))['params']
    initial_seed = cfg['SEED'] if args.initialization_seed is None else args.initialization_seed
    samples = factual_rollout(weights,cfg,seeds,args.seed,args.max_steps,initial_seed)
    result = summarize(samples,weights['params']['concept_adapter'],seeds,cfg['SRU_CONCEPT_MODE'])
    result.update(mode=cfg['SRU_CONCEPT_MODE'],checkpoint=str(args.checkpoint.resolve()),worlds=seeds,
                  concept_initialization_seed=initial_seed,
                  max_steps_per_world=args.max_steps,action_dynamics_seed=args.seed,
                  population='Original-policy prefix from reset on each listed seed; terminal and later padded frames excluded after its final decision.')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    tmp = args.out.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(args.out)
    print(f'Wrote {result["factual_decisions"]} factual decisions to {args.out}',flush=True)


if __name__ == '__main__':
    main()
