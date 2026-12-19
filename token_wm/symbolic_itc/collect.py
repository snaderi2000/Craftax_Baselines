"""Export single-episode supervised traces from the frozen SRU V3 trail policy."""
import argparse
import json
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from craftax.craftax_env import make_craftax_env_from_name

from .model import OBS_SIZE, split_observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, required=True, help='Architecture folder containing inference_config.json and run_manifest.json')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--first-seed', type=int, required=True)
    parser.add_argument('--episodes', type=int, default=1)
    parser.add_argument('--max-steps', type=int, default=10000)
    parser.add_argument('--parallel', type=int, default=1, help='Roll out this many independent worlds together')
    args = parser.parse_args()
    if not (args.parallel > 0 and args.episodes > 0 and args.max_steps > 0 and 0 <= args.first_seed <= 2**32-args.episodes):
        parser.error('Invalid episode count, step limit or seed range')
    cfg = json.loads((args.study/'inference_config.json').read_text())
    manifest = json.loads((args.study/'run_manifest.json').read_text())
    # Restore using the exact policy/wrapper revision that produced this checkpoint.
    trainer = next(Path(s) for s in manifest['command'] if s.endswith('/ppo_rnn_og.py'))
    sys.path.insert(0, str(trainer.parent))
    from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
    from symbolic_map_memory import with_map_memory, simulator_state
    from symbolic_motion_inputs import with_motion_inputs
    from wrappers import ClassicDeathPenaltyWrapper
    if cfg['ENV_NAME'] != 'Craftax-Classic-Symbolic-v1' or cfg.get('SRU_EPISODE_MEMORY') != 'trail':
        parser.error('Collector expects a Classic symbolic SRU trail policy')
    raw = make_craftax_env_from_name(cfg['ENV_NAME'], False)
    env = with_motion_inputs(with_map_memory(ClassicDeathPenaltyWrapper(raw, cfg['DEATH_PENALTY']), cfg), cfg)
    net = ActorCriticRNN(17, cfg)
    path = args.checkpoint.resolve()
    payload = path/'default' if (path/'default').is_dir() else path
    with ocp.PyTreeCheckpointer() as reader:
        sharding = jax.sharding.SingleDeviceSharding(jax.local_devices()[0])
        restore = jax.tree.map(lambda _: ocp.ArrayRestoreArgs(sharding=sharding), reader.metadata(str(payload)))
        params = reader.restore(str(payload), restore_args=restore)['params']

    chunk = min(64, args.max_steps)
    batch = min(args.parallel, args.episodes)
    reset = jax.jit(jax.vmap(lambda k: env.reset(k, env.default_params)))
    step = jax.vmap(lambda k, s, a: env.step(k, s, a, env.default_params))

    def encode(obs):
        terrain, mobs, player = split_observation(obs[..., :OBS_SIZE])
        return dict(terrain=terrain.astype(jnp.uint8), mobs=mobs.astype(jnp.uint8), player=player)

    @jax.jit
    def collect(carry, params):
        def advance(carry, _):
            obs, state, hidden, keys = carry
            keys = jax.vmap(lambda k: jax.random.split(k, 3))(keys)
            hidden, pi, _ = net.apply(params, hidden, (obs[None], jnp.zeros((1, batch), bool)))
            action = jax.vmap(jax.random.categorical)(keys[:, 1], pi.logits[0])
            nxt, state2, reward, done, _ = step(keys[:, 2], state, action)
            pre, post = simulator_state(state), simulator_state(state2)
            delta_xy = (post.player_position-pre.player_position)[:, ::-1]
            record = dict(**encode(nxt), act=action, reward=reward, done=done,
                          delta_xy=delta_xy, new_achievements=post.achievements & ~pre.achievements)
            return (nxt, state2, hidden, keys[:, 0]), record
        return jax.lax.scan(advance, carry, None, length=chunk)

    args.out.mkdir(parents=True, exist_ok=True)
    for first in range(args.first_seed, args.first_seed + args.episodes, batch):
        nlanes = min(batch, args.first_seed + args.episodes - first)
        seeds = np.arange(first, first+nlanes, dtype=np.uint32)
        if any((args.out/f'seed_{seed}.npz').exists() for seed in seeds):
            raise FileExistsError(f'Output already exists for batch starting at {first}')
        keys = jax.vmap(jax.random.PRNGKey)(np.pad(seeds, (0,batch-nlanes), mode='edge'))
        keys = jax.vmap(lambda k: jax.random.split(k, 2))(keys)
        initial, state = reset(keys[:, 0])
        initial_tokens = jax.device_get(encode(initial))
        carry = initial, state, initialize_recurrent_carry(batch, cfg), keys[:, 1]
        parts = []
        finished = np.zeros(nlanes, dtype=bool)
        for offset in range(0, args.max_steps, chunk):
            carry, records = collect(carry, params)
            records = jax.device_get(records)
            parts.append(records)
            finished |= records['done'][:, :nlanes].any(axis=0)
            if finished.all():
                break
        for lane, seed in enumerate(seeds):
            episode = {k: np.concatenate([p[k][:, lane] for p in parts])[:args.max_steps]
                       for k in parts[0]}
            ends = np.flatnonzero(episode['done'])
            length = int(ends[0])+1 if ends.size else len(episode['done'])
            episode = {k: v[:length] for k,v in episode.items()}
            for k, value in initial_tokens.items():
                episode[k] = np.concatenate([value[lane:lane+1], episode[k]])
            dest = args.out/f'seed_{seed}.npz'
            with dest.open('xb') as stream:
                np.savez_compressed(stream, **episode, seed=seed, checkpoint=str(path))
        print(f'Wrote {nlanes} worlds starting at seed {first}', flush=True)


if __name__ == '__main__':
    main()
