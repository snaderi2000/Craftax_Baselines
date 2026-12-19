"""Collect paired action-outcome examples from naturally encountered low-water states."""
import argparse
import json
from pathlib import Path

import numpy as np
import orbax.checkpoint as ocp
from craftax.craftax_env import make_craftax_env_from_name

from concept_mapping.audit_v2_plant_replays import archive_fields
from evaluate_reward_shaped_ppo import jax, jnp
from models.actor_critic_map_mlp import map_mlp_network
from symbolic_map_memory import with_map_memory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=413205)
    parser.add_argument('--screen-worlds', type=int, default=256)
    parser.add_argument('--decisions', type=int, default=128)
    parser.add_argument('--eval-worlds', type=int, default=512)
    args = parser.parse_args()
    if args.screen_worlds <= 0 or args.screen_worlds % 64 or not 0 < args.decisions <= args.screen_worlds or args.eval_worlds < 1:
        parser.error('Screen a positive multiple of 64 worlds, with a valid decision count and evaluation count')
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out/'bank.npz').exists():
        raise FileExistsError(out/'bank.npz')
    cfg = json.loads((args.study/'inference_config.json').read_text())
    checkpoint = json.loads((args.study/'progress.json').read_text())['final_checkpoint']
    env = with_map_memory(make_craftax_env_from_name(cfg['ENV_NAME'], False), cfg)
    net = map_mlp_network(cfg)
    params = ocp.PyTreeCheckpointer().restore(str(Path(checkpoint)/'default'))['params']
    keys = jax.vmap(jax.random.PRNGKey)
    split = jax.vmap(lambda key: jax.random.split(key, 3))
    categorical = jax.vmap(jax.random.categorical)
    reset = jax.vmap(lambda key: env.reset(key, env.default_params))
    step = jax.vmap(lambda key, state, act: env.step(key, state, act, env.default_params))

    @jax.jit
    def collect(worlds, streams):
        obs, state = reset(worlds)
        def tick(c):
            t, obs, state, streams, finished, found, saved_obs, saved_state, active_steps = c
            fields = archive_fields(obs, state.env_state)
            hit = (~finished) & fields['planted'] & fields['drink_ready'] & (fields['drink'] <= 3)
            def save(new, old):
                return jnp.where(hit.reshape((-1,) + (1,)*(new.ndim-1)), new, old)
            saved_obs, saved_state = jax.tree_util.tree_map(save, (obs,state), (saved_obs,saved_state))
            ks = split(streams)
            pi, _ = net.apply(params, obs)
            obs, state, _, done, _ = step(ks[:,2], state, categorical(ks[:,1], pi.logits))
            return (t+1, obs, state, ks[:,0], finished | hit | done, found | hit,
                    saved_obs, saved_state, active_steps + (~finished & ~hit).sum())
        n = len(worlds)
        result = jax.lax.while_loop(lambda c: (c[0]<1000) & ~c[4].all(), tick,
            (0, obs, state, streams, jnp.zeros(n,bool), jnp.zeros(n,bool), obs, state, 0))
        return result[5], result[6], result[7], result[8], result[0]*n

    @jax.jit
    def branches(obs, state, candidate_keys, follow_keys):
        pi, _ = net.apply(params, obs)
        ks = split(candidate_keys)
        first = categorical(ks[:,0], pi.logits)
        alternatives = (pi.logits/2).at[jnp.arange(len(first)), first].set(-jnp.inf)
        second = categorical(ks[:,1], alternatives)
        actions = jnp.stack((first, second), axis=1)
        # Each proposed action gets the exact same four stochastic continuations.
        initial_actions = jnp.repeat(actions, 4, axis=1).reshape(-1)
        obs, state = jax.tree_util.tree_map(lambda a: jnp.repeat(a, 8, axis=0), (obs,state))
        streams = jnp.broadcast_to(follow_keys[:,None,:,:], (len(first),2,4,2)).reshape(-1,2)
        ks = split(streams)
        obs, state, _, done, _ = step(ks[:,2], state, initial_actions)
        won = state.env_state.achievements.all(axis=-1)
        finished = done | won
        def tick(c):
            obs, state, streams, finished, won, steps, t = c
            ks = split(streams)
            pi, _ = net.apply(params, obs)
            obs, state, _, done, _ = step(ks[:,2], state, categorical(ks[:,1], pi.logits))
            won = won | (~finished & state.env_state.achievements.all(axis=-1))
            return obs, state, ks[:,0], finished | done | won, won, steps+(~finished).sum(), t+1
        result = jax.lax.while_loop(lambda c: ~c[3].all(), tick,
            (obs, state, ks[:,0], finished, won, len(finished), 1))
        return actions, result[4].reshape(len(first),2,4), result[5], result[6]*len(finished)

    rng = np.random.default_rng(args.seed)
    world_ids = rng.choice(2**31, size=args.screen_worlds+args.eval_worlds, replace=False).astype(np.uint32)
    old_worlds = json.loads((args.study/'evaluation_wallclock/summary.json').read_text())['world_seeds_file']
    from fixed_world_seeds import read_world_seeds
    assert set(world_ids.tolist()).isdisjoint(read_world_seeds(old_worlds))
    (out/'heldout.json').write_text(json.dumps(dict(world_seeds=world_ids[args.screen_worlds:].tolist())))
    saved, selected = [], []
    live_steps = slots = 0
    for group in world_ids[:args.screen_worlds].reshape(-1,64):
        found, obs, state, live, executed = collect(keys(group), keys(rng.integers(2**32,size=len(group),dtype=np.uint32)))
        lanes = np.flatnonzero(np.asarray(found))
        if len(lanes):
            selected.extend(group[lanes].tolist())
            saved.append(jax.tree_util.tree_map(lambda a: np.asarray(a[lanes]), (obs,state)))
        live_steps += int(live)
        slots += int(executed)
    if len(selected) < 2:
        raise RuntimeError(f'Only {len(selected)} opportunities found')
    obs, state = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *saved)
    n = min(args.decisions, len(selected))
    ix = rng.choice(len(selected), size=n, replace=False)
    candidates, outcomes = [], []
    for start in range(0, n, 16):
        batch = ix[start:start+16]
        padded = np.resize(batch, 16)
        sub_obs, sub_state = jax.tree_util.tree_map(lambda a: a[padded], (obs, state))
        action_keys = keys(rng.integers(2**32, size=16, dtype=np.uint32))
        future = keys(rng.integers(2**32, size=64, dtype=np.uint32)).reshape(16,4,2)
        actions, wins, live, executed = branches(sub_obs, sub_state, action_keys, future)
        candidates.extend(np.asarray(actions)[:len(batch)])
        outcomes.extend(np.asarray(wins)[:len(batch)])
        live_steps += int(live)
        slots += int(executed)
        print(f'Compared actions at {len(outcomes)}/{n} states', flush=True)
    np.savez_compressed(out/'bank.npz', observations=obs[ix], actions=np.asarray(candidates),
                        wins=np.asarray(outcomes), worlds=np.asarray(selected)[ix])
    difference = np.asarray(outcomes).mean(axis=2)
    report = dict(checkpoint=checkpoint, seed=args.seed, screened=args.screen_worlds, eligible_worlds=len(selected), used=n,
                  different_win_rates=int((difference[:,0]!=difference[:,1]).sum()),
                  active_transitions=live_steps, simulator_slots=slots, repeats=4)
    (out/'collection.json').write_text(json.dumps(report, indent=2)+'\n')
    print(report, flush=True)


if __name__ == '__main__':
    main()
