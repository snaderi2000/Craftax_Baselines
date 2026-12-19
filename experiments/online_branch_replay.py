"""Factual simulator targets and orientation-invariant replay for online branch search."""
from collections import defaultdict

import jax.numpy as jnp
import numpy as np

from models.all_action_search import PlanningHistory, grid_codes


class FactualHistory(PlanningHistory):
    def step(self, key, state, action, params):
        obs, nxt, reward, done, info = super().step(key, state, action, params)
        # Inside the auto-reset wrapper, obs still belongs to the action's episode.
        terrain, mob = grid_codes(obs)
        root_terrain, root_mob = grid_codes(state.history)
        example = dict(root_terrain=root_terrain.astype(jnp.uint8),
                       root_mob=root_mob.astype(jnp.uint8),
                       root_player=state.history[:, 1323:],
                       terrain=terrain.astype(jnp.uint8), mob=mob.astype(jnp.uint8),
                       player=obs[1323:1345], delta=obs[-2:].astype(jnp.int8))
        return obs, nxt, reward, done, dict(info, world_transition=example)


# Row-major indices of the 3x3 centered patch after rotating facing to the top.
_patch = np.arange(63).reshape(7, 9)[2:5, 3:6]
PATCH = np.stack([np.rot90(_patch, k).ravel() for k in (-1, 1, 0, 2)])


class RolloutIndex:
    def __init__(self, data, episodes):
        self.episodes = episodes
        self.action = data['action']
        before = data['root_player'][:, -1]
        patch = PATCH[before[:, 16:20].argmax(1)]
        self.patch = np.take_along_axis(data['root_terrain'][:, -1], patch, 1)
        after = np.take_along_axis(data['terrain'], patch, 1)
        self.counts = np.rint(10 * before[:, :12]).astype(np.int16)
        delta = np.rint(10 * data['player'][:, :12]).astype(np.int16) - self.counts
        stationary = ((self.action == 0) | (self.action > 4)) & ~(data['delta'] != 0).any(1)
        self.groups = defaultdict(list)
        self.attempts = {}
        self.effects = {}
        # Encodes (action, pre-action front tile).
        buckets = self.action.astype(np.int32) * 17 + self.patch[:, 1]
        for bucket in np.unique(buckets[stationary]):
            self.attempts[bucket] = np.flatnonzero(stationary & (buckets == bucket))
        changed = (after != self.patch)
        for i in np.flatnonzero(stationary & (changed.any(1) | delta.any(1))):
            atoms = tuple((int(j), int(self.patch[i,j]), int(after[i,j])) for j in np.flatnonzero(changed[i]))
            atoms += tuple((int(j + 9), int(delta[i,j])) for j in np.flatnonzero(delta[i]))
            self.groups[(int(self.action[i]), atoms)].append(i)
            self.effects[i] = frozenset(atoms)


class Replay:
    """Ring of whole real rollouts. Episodes can span any number of rollouts."""
    def __init__(self, rollouts, lanes, seed, paired, *, min_effect_episodes=2):
        if type(min_effect_episodes) is not int or min_effect_episodes < 1:
            raise ValueError("min_effect_episodes must be a positive integer")
        self.min_effect_episodes = min_effect_episodes
        self.capacity = rollouts
        self.paired = paired
        self.rng = np.random.default_rng(seed)
        self.episode = np.arange(lanes, dtype=np.int64)
        self.blocks = []

    def add(self, rollout):
        done = rollout['done']
        lanes = done.shape[1]
        episodes = self.episode + lanes * (done.cumsum(0) - done)
        self.episode += lanes * done.sum(0)
        block = {k: np.asarray(v).reshape(-1, *v.shape[2:]) for k, v in rollout.items()}
        index = RolloutIndex(block, episodes.ravel()) if self.paired else None
        self.blocks.append((block, index))
        if len(self.blocks) > self.capacity:
            self.blocks.pop(0)

    def sample(self, batch, updates):
        rng = self.rng
        size = len(self.blocks[0][0]['done'])
        rows = rng.integers(len(self.blocks)*size, size=(updates, batch))
        pairs = 0
        if self.paired:
            members = defaultdict(list)
            attempts = defaultdict(list)
            for b, (_, ix) in enumerate(self.blocks):
                for key, items in ix.groups.items():
                    members[key].extend((b, i) for i in items)
                for key, items in ix.attempts.items():
                    attempts[key].append(items + b * size)
            attempts = {k:np.concatenate(v) for k,v in attempts.items()}
            groups, weights = [], []
            for (action, atoms), items in members.items():
                worlds = defaultdict(list)
                for b, i in items:
                    worlds[self.blocks[b][1].episodes[i]].append((b, i))
                if len(worlds) >= self.min_effect_episodes:
                    groups.append((action, frozenset(atoms), list(worlds.values())))
                    weights.append(1 / np.sqrt(len(worlds)))
            if groups:
                choices = rng.choice(len(groups), size=(updates, batch//8), p=weights/np.sum(weights))
                for u, choice in enumerate(choices):
                    for j, g in enumerate(choice):
                        act, atoms, worlds = groups[g]
                        world = worlds[rng.integers(len(worlds))]
                        b, i = world[rng.integers(len(world))]
                        pos = self.blocks[b][1]
                        pool = attempts[act * 17 + int(pos.patch[i, 1])]
                        subset = rng.choice(pool, min(64,len(pool)), replace=False)
                        near = []
                        for candidate in subset:
                            c, n = divmod(int(candidate), size)
                            ix = self.blocks[c][1]
                            if ix.episodes[n] == pos.episodes[i] or atoms <= ix.effects.get(n, frozenset()):
                                continue
                            dist = np.count_nonzero(ix.patch[n] != pos.patch[i]) + np.abs(ix.counts[n]-pos.counts[i]).sum()
                            near.append((dist, candidate))
                        if near:
                            best = min(d for d,_ in near)
                            miss = rng.choice([v for d,v in near if d == best])
                            rows[u, 2*j:2*j+2] = b*size+i, miss
                            pairs += 1
        flat = rows.ravel()
        batch_data = {}
        for k, exemplar in self.blocks[0][0].items():
            arr = np.empty((len(flat), *exemplar.shape[1:]), exemplar.dtype)
            for b, (block, _) in enumerate(self.blocks):
                mask = flat // size == b
                arr[mask] = block[k][flat[mask] % size]
            batch_data[k] = arr.reshape(updates, batch, *arr.shape[1:])
        return batch_data, pairs
