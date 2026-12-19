"""One learned decision after obtaining the iron pickaxe in Craftax Classic."""
import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / 'concept_mapping/runs/wide_sru_20p2b_fading_trail'
# The checkpoint uses the packed recurrent implementation from this study.
sys.path[:0] = [str(STUDY / 'trainer'), str(ROOT)]
import flax.linen as nn
from flax import serialization, struct
import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from craftax.craftax_env import make_craftax_env_from_name
from craftax.craftax_classic.constants import Achievement, BlockType, DIRECTIONS
import models
models.__path__.append(str(ROOT / 'models'))  # Local navigator alongside the packed trainer.
from models.pinned_board import PinnedBoardPolicy, WALKABLE_IDS
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
from symbolic_map_memory import ClassicMapMemoryWrapper, simulator_state, LOCAL_SIZE
from symbolic_motion_inputs import with_motion_inputs

DIAMOND = Achievement.COLLECT_DIAMOND.value
ORE = BlockType.DIAMOND.value + 1
FIRST_PIN = 18  # Pass, 17 one-step primitive actions, then 64 x 64 destinations.
OPTION_LIMIT = 96


def write_json(path, value):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def keys(seeds, tick, stream):
    return jax.vmap(lambda seed, t: jax.random.fold_in(
        jax.random.fold_in(jax.random.PRNGKey(seed), stream), t))(seeds, tick)


def select(mask, new, old):
    return jax.tree_util.tree_map(
        lambda x, y: jnp.where(mask.reshape(mask.shape + (1,) * (x.ndim - 1)), x, y), new, old)


class Selector(nn.Module):
    @nn.compact
    def __call__(self, board, pos, allow_pin):
        grid = board[:, :64*64*3].reshape((-1, 64, 64, 3))
        terrain = grid[..., 0].astype(jnp.int32)
        offsets = jnp.indices((64, 64)).transpose(1, 2, 0)[None] - pos[:, None, None]
        dist = abs(offsets).sum(-1)
        valid = jnp.isin(terrain, jnp.asarray(WALKABLE_IDS)) & (dist > 0) & (dist <= 32)
        cells = jnp.concatenate((nn.Embed(18, 8)(terrain), grid[..., 1:2],
                                 grid[..., 2:] / 31, offsets / 32.), axis=-1)
        cells = nn.relu(nn.Conv(16, (3, 3))(cells))
        cells = nn.relu(nn.Conv(16, (3, 3))(cells))
        # Preserve coarse spatial layout for the map-aware direct-action control.
        regions = nn.max_pool(cells, window_shape=(8, 8), strides=(8, 8))
        context = nn.relu(nn.Dense(64)(jnp.concatenate((
            regions.reshape(len(pos), -1), board[:, 64*64*3:]), -1)))
        mode = nn.Dense(3)(context)
        mode = mode.at[:, 2].set(jnp.where(allow_pin & valid.any((1, 2)), mode[:, 2], -1e9))
        mode = jax.nn.log_softmax(mode)
        direct = jax.nn.log_softmax(nn.Dense(17)(context)) + mode[:, 1:2]
        pin_scores = nn.Dense(1)(nn.relu(cells + nn.Dense(16)(context)[:, None, None]))[..., 0]
        pin = jax.nn.log_softmax(jnp.where(valid, pin_scores, -1e9).reshape(len(pos), -1))
        return jnp.concatenate((mode[:, :1], direct, pin + mode[:, 2:3]), -1), nn.Dense(1)(context)[:, 0]


@struct.dataclass
class Frame:
    obs: object
    state: object
    board: object
    memory: object
    hidden: object
    done: object


@struct.dataclass
class Outcomes:
    frame: object
    arrived: object
    known_mined: object
    died: object


class Pilot:
    def __init__(self, config, follower):
        sim = make_craftax_env_from_name(config['ENV_NAME'], False)
        self.env = with_motion_inputs(sim, config)
        self.board = ClassicMapMemoryWrapper(sim, global_readout=True, single_map=True, board_only=True)
        self.net = ActorCriticRNN(17, config)
        self.follower = follower
        self.config = config

    def reset(self, seed):
        obs, state = self.env.reset(jax.random.PRNGKey(seed), self.env.default_params)
        board, memory = self.board.initialize(obs[:LOCAL_SIZE], simulator_state(state))
        return Frame(obs, state, board, memory.replace(env_state=None),
                     initialize_recurrent_carry(1, self.config)[0], jnp.array(False))

    def step(self, key, frame, action, hidden):
        obs, state, _, done, _ = self.env.step(key, frame.state, action, self.env.default_params)
        raw = simulator_state(state)
        memory = frame.memory.replace(position=raw.player_position, last_position=raw.player_position,
                                      elapsed=frame.memory.elapsed+1)
        board, memory = self.board.observe(obs[:LOCAL_SIZE], memory)
        return Frame(obs, state, board, memory, hidden, done)

    def ordinary(self, params, frame):
        h, pi, _ = self.net.apply(params, frame.hidden, (frame.obs[None], jnp.zeros((1,len(frame.obs)),bool)))
        return h, pi.logits[0]

    @staticmethod
    def eligible(frame):
        raw = simulator_state(frame.state)
        return ~frame.done & (raw.inventory.iron_pickaxe > 0) & ~raw.achievements[:, DIAMOND]

    def prefix(self, params, seeds):
        frame = jax.vmap(self.reset)(seeds)
        def active(f):
            return ~f.done & ~self.eligible(f)
        def step(f):
            tick = simulator_state(f.state).timestep
            h, logits = self.ordinary(params, f)
            act = jax.vmap(jax.random.categorical)(keys(seeds, tick, 1), logits)
            candidate = jax.vmap(self.step)(keys(seeds, tick, 2), f, act, h)
            return select(active(f), candidate, f)
        return jax.lax.while_loop(lambda f: active(f).any(), step, frame)

    def continuation(self, base, follower_params, frame, choice, seeds, horizon, execute_pin=True):
        available = self.eligible(frame)
        supplied = available & (choice >= FIRST_PIN)
        pin_idx = jnp.maximum(choice-FIRST_PIN, 0)
        pins = jnp.stack((pin_idx // 64, pin_idx % 64), axis=-1)
        known = frame.memory.terrain == ORE
        raw_start = simulator_state(frame.state)
        r, c = raw_start.player_position.T
        dead_start = frame.done & ((raw_start.player_health <= 0) | (raw_start.map[jnp.arange(len(seeds)), r, c] == BlockType.LAVA.value))
        initial = Outcomes(frame, jnp.zeros_like(supplied), jnp.zeros_like(supplied), dead_start)
        def advance(carry):
            t, outcomes = carry
            f = outcomes.frame
            raw = simulator_state(f.state)
            h, logits = self.ordinary(base, f)
            walking = supplied & ~outcomes.arrived & ~f.done & (t < OPTION_LIMIT) & ~raw.achievements[:, DIAMOND]
            def navigate(normal):
                pi, _ = self.follower.apply(follower_params, f.board, pins)
                return jnp.where(walking[:, None], pi.logits, normal)
            logits = jax.lax.cond(walking.any() & execute_pin, navigate, lambda x: x, logits)
            act = jax.vmap(jax.random.categorical)(keys(seeds, raw.timestep, 1), logits)
            direct = available & (choice > 0) & (choice < FIRST_PIN) & (t == 0)
            act = jnp.where(direct, choice - 1, act)
            updated = jax.vmap(self.step)(keys(seeds, raw.timestep, 2), f, act, h)
            updated = select(~f.done, updated, f)
            after = simulator_state(updated.state)
            reached = walking & (updated.memory.position == pins).all(-1) & ~updated.done
            front = raw.player_position + DIRECTIONS[raw.player_direction]
            row, col = front.T
            known_front = known[jnp.arange(len(seeds)), row.clip(0,63), col.clip(0,63)]
            mined = (~raw.achievements[:, DIAMOND] & after.achievements[:, DIAMOND] & known_front
                     & ((front >= 0) & (front < 64)).all(-1))
            r, c = after.player_position.T
            death = updated.done & ((after.player_health <= 0) |
                                    (after.map[jnp.arange(len(seeds)),r,c] == BlockType.LAVA.value))
            return t+1, Outcomes(updated, outcomes.arrived | reached, outcomes.known_mined | (mined & (t < 100)),
                                 outcomes.died | death)
        return jax.lax.while_loop(lambda x: (x[0] < horizon) & (~x[1].frame.done).any(), advance,
                                  (jnp.array(0), initial))[1]


def make_update(model, optimizer):
    @jax.jit
    def update(params, opt_state, board, pos, pin, choices, old_lp, old_value, returns, mask):
        adv = returns - old_value
        count = jnp.maximum(1., mask.sum())
        mean = (mask * adv).sum() / count
        adv = (adv-mean) / jnp.sqrt((mask * (adv-mean)**2).sum()/count + 1e-6)
        def epoch(carry, _):
            def loss(p):
                lp, v = model.apply(p, board, pos, pin)
                selected = jnp.take_along_axis(lp, choices[:,None], axis=1)[:,0]
                ratio = jnp.exp(selected - old_lp)
                surrogate = jnp.minimum(adv * ratio, adv * ratio.clip(.8,1.2))
                entropy = -(jnp.exp(lp)*lp).sum(-1)
                return (mask * (-surrogate + .5*(v-returns)**2 - .005*entropy)).sum()/count
            p, s = carry
            changes, s = optimizer.update(jax.grad(loss)(p), s, p)
            return (optax.apply_updates(p,changes),s), None
        return jax.lax.scan(epoch,(params,opt_state),None,length=4)[0]
    return update


def load_policies(checkpoint):
    cfg = json.loads((STUDY/'trail/gru/inference_config.json').read_text())
    cfg['DATA_PARALLEL_DEVICES'] = 1
    payload = checkpoint/'default' if (checkpoint/'default').is_dir() else checkpoint
    base = ocp.PyTreeCheckpointer().restore(str(payload.resolve()))['params']
    if not np.any(np.asarray(base['params']['trail_weights'])):
        raise ValueError('Expected trained fading-trail weights')
    follower, params = PinnedBoardPolicy.from_pilot(ROOT/'concept_mapping/runs/pinned_board_120m_pilot')
    return Pilot(cfg, follower), base, params


def train_and_test(args, checkpoint):
    out = args.out
    pilot, base, worker = load_policies(checkpoint)
    prefix = jax.jit(pilot.prefix)
    rollout = jax.jit(pilot.continuation)
    model = Selector()
    score = jax.jit(model.apply)
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(3e-4))
    update = make_update(model, opt)
    rng = np.random.default_rng(281126)
    heldout = np.array(json.loads((ROOT/'concept_mapping/runs/wide_sru_20p2b_actor_plant_bit_500m/worlds.json').read_text())['world_seeds'], np.uint32)
    train = rng.integers(0, 2**32, size=args.train_worlds, dtype=np.uint32)
    assert len(np.unique(train)) == len(train) and not np.intersect1d(train, heldout).size
    if args.eval_worlds > len(heldout):
        raise ValueError('Insufficient evaluation worlds')
    batch = args.batch
    def status(stage, **details):
        write_json(out/'progress.json', dict(stage=stage,checkpoint=str(checkpoint),time=time.time(),**details))
        print(stage, details, flush=True)
    def choose(p, f, allow, seeds):
        lp, value = score(p, f.board, f.memory.position, allow)
        acts = jax.vmap(jax.random.categorical)(keys(seeds, jnp.zeros(len(seeds),jnp.int32), 3), lp)
        return acts, jnp.take_along_axis(lp, acts[:,None], axis=1)[:,0], value

    status('collecting_iron_pickaxe_states')
    bank = []
    for start in range(0,len(train),batch):
        f = prefix(base, train[start:start+batch])
        keep = np.flatnonzero(np.asarray(pilot.eligible(f)))
        if keep.size:
            bank.append(jax.tree_util.tree_map(lambda a: np.asarray(a)[keep], f))
    if not bank:
        raise RuntimeError('No training episodes reached the iron pickaxe with diamond missing')
    bank = jax.tree_util.tree_map(lambda *xs: np.concatenate(xs), *bank)
    def draw():
        ix = rng.integers(len(bank.obs),size=batch)
        return jax.tree_util.tree_map(lambda a: jnp.asarray(a[ix]),bank)

    f = draw()
    fresh = model.init(jax.random.PRNGKey(281126),f.board,f.memory.position,True)
    # Test fixed, randomly supplied pins before fitting the destination selector.
    counts = dict(eligible=0, ordinary=0, follower=0)
    for start in range(0, min(256, len(bank.obs)),batch):
        ix = np.arange(start,min(start+batch,len(bank.obs),256))
        f = jax.tree_util.tree_map(lambda a: jnp.asarray(a[np.resize(ix,batch)]),bank)
        lp, _ = score(fresh,f.board,f.memory.position,True)
        seeds = rng.integers(0,2**32,size=batch,dtype=np.uint32)
        valid = lp[:, FIRST_PIN:] > -1e8
        choice = FIRST_PIN + jax.vmap(jax.random.categorical)(
            keys(seeds,jnp.zeros(batch,jnp.int32),4),jnp.where(valid,0.,-1e9))
        choice = jnp.where(valid.any(-1), choice, 0)
        counts['eligible'] += int(np.sum(np.asarray(choice)[:len(ix)] >= FIRST_PIN))
        for key, enable in [('ordinary',False),('follower',True)]:
            result = rollout(base,worker,f,choice,seeds,OPTION_LIMIT,enable)
            counts[key] += int(np.asarray(result.arrived)[:len(ix)].sum())
    write_json(out/'supplied_waypoints.json',counts)
    params = {arm:fresh for arm in ('map_direct','waypoint')}
    states = {arm:opt.init(fresh) for arm in params}
    status('training_selectors',eligible_training_worlds=len(bank.obs),supplied_pin_check=counts)
    for t in range(args.updates):
        f = draw()
        seeds = rng.integers(0,2**32,size=batch,dtype=np.uint32)
        baseline = rollout(base,worker,f,jnp.zeros(batch,jnp.int32),seeds,args.horizon,False)
        def utility(result):
            ach = simulator_state(result.frame.state).achievements
            return ach[:,DIAMOND].astype(jnp.float32) + ach.all(-1) - (result.died & ~ach.all(-1)).astype(jnp.float32)
        reference = utility(baseline)
        for arm, p in params.items():
            allow = arm == 'waypoint'
            acts, lp, v = choose(p,f,allow,seeds)
            result = rollout(base,worker,f,acts,seeds,args.horizon,allow)
            # A paired pass rollout supplies an action-independent variance reduction baseline.
            ret = utility(result) - reference
            params[arm],states[arm] = update(p,states[arm],f.board,f.memory.position,allow,acts,lp,v,ret,jnp.ones(batch))
        if (t+1)%16 == 0:
            status('training_selectors',updates=t+1)
    for arm, p in params.items():
        if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree_util.tree_leaves(p)):
            raise ValueError(f'Nonfinite selector weights in {arm}')
        (out/(arm+'.msgpack')).write_bytes(serialization.to_bytes(p))
    status('paired_evaluation',worlds=args.eval_worlds)
    rows = []
    with (out/'episodes.csv').open('w',newline='') as report:
        writer = None
        for start in range(0,args.eval_worlds,batch):
            seeds = heldout[start:min(start+batch,args.eval_worlds)]
            group = np.resize(seeds,batch)
            f = prefix(base,group)
            eligible = np.asarray(pilot.eligible(f))
            known = np.asarray((f.memory.terrain == ORE).any((1,2)))
            for arm in ('trail','map_direct','waypoint'):
                acts = (jnp.zeros(batch,jnp.int32) if arm=='trail' else
                        choose(params[arm],f,arm=='waypoint',group)[0])
                result = rollout(base,worker,f,acts,group,10000,arm=='waypoint')
                if not np.all(np.asarray(result.frame.done)):
                    raise RuntimeError('Episode exceeded the evaluation horizon')
                ach = np.asarray(simulator_state(result.frame.state).achievements)
                choice, arrived, mined, died = map(np.asarray,(acts,result.arrived,result.known_mined,result.died))
                for i, seed in enumerate(seeds):
                    row = dict(arm=arm,seed=int(seed),eligible=int(eligible[i]),known_diamond=int(known[i]),
                               choice=int(choice[i]) if eligible[i] else -1,arrived=int(arrived[i]),
                               mined_known_within_100=int(mined[i]),diamond=int(ach[i,DIAMOND]),
                               all22=int(ach[i].all()),death_before_win=int(died[i] and not ach[i].all()))
                    if writer is None:
                        writer = csv.DictWriter(report,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
            report.flush()
            status('paired_evaluation',worlds_finished=start+len(seeds),worlds=args.eval_worlds)
    outcomes = {}
    for arm in ('trail','map_direct','waypoint'):
        arm_rows = [r for r in rows if r['arm']==arm]
        for label, group in [('all',arm_rows),('known_at_pickaxe',[r for r in arm_rows if r['eligible'] and r['known_diamond']]),
                             ('unknown_at_pickaxe',[r for r in arm_rows if r['eligible'] and not r['known_diamond']])]:
            outcomes[f'{arm}/{label}'] = dict(worlds=len(group),**{
                k:sum(r[k] for r in group) for k in ('diamond','all22','death_before_win','mined_known_within_100','arrived')})
    paired = {}
    treated = [r for r in rows if r['arm']=='waypoint']
    interval_rng = np.random.default_rng(48271)
    for arm in ('trail','map_direct'):
        control = [r for r in rows if r['arm']==arm]
        assert [r['seed'] for r in treated] == [r['seed'] for r in control]
        for metric in ('all22','diamond','death_before_win','mined_known_within_100'):
            pairs = [(a,b) for a,b in zip(treated,control) if metric!='mined_known_within_100'
                     or (a['eligible'] and a['known_diamond'])]
            if not pairs:
                continue
            delta = np.asarray([a[metric]-b[metric] for a,b in pairs])
            resamples = interval_rng.choice(delta, (2000,len(delta)), replace=True).mean(1)
            paired[f'waypoint_vs_{arm}/{metric}'] = dict(worlds=len(delta),
                difference_points=float(100*delta.mean()), ci95_points=(100*np.quantile(resamples,[.025,.975])).tolist(),
                waypoint_only=int((delta==1).sum()), comparator_only=int((delta==-1).sum()))
    write_json(out/'results.json',dict(paired=paired,checkpoint=str(checkpoint),settings=vars(args) | {'out':str(out),'checkpoint':str(checkpoint)},
                                       outcomes=outcomes,supplied_waypoints=counts))
    status('complete')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--batch',type=int,default=32)
    parser.add_argument('--train-worlds',type=int,default=512)
    parser.add_argument('--updates',type=int,default=128)
    parser.add_argument('--horizon',type=int,default=256)
    parser.add_argument('--eval-worlds',type=int,default=2048)
    args=parser.parse_args()
    if min(args.batch,args.updates,args.horizon,args.eval_worlds,args.train_worlds)<=0 or args.train_worlds%args.batch:
        parser.error('Positive sizes and complete training batches required')
    args.out.mkdir(parents=True,exist_ok=False)
    try:
        train_and_test(args,args.checkpoint)
    except Exception as exc:
        write_json(args.out/'progress.json', dict(stage='failed',error=str(exc),checkpoint=str(args.checkpoint)))
        raise
