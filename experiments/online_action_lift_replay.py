"""Zero-prior online Action-Lift + Spatial-Lift Zipf replay for branch search.

Discovers causal action effects directly from stationary per-coordinate state
differences (no rotation, no 3x3 crop, no inventory-slot or mob priors),
deduplicates twin coordinates, keeps a bounded persistent reservoir for rare
folders outside the rollout ring, and weights folders by smoothed Zipf rarity
times world-model learning progress.
"""
from collections import defaultdict

import numpy as np

TERRAIN_CELLS = 63
TERRAIN_CLASSES = 17
TERRAIN_DIM = TERRAIN_CELLS * TERRAIN_CLASSES  # 1071
MOB_BITS = 4
MOB_DIM = TERRAIN_CELLS * MOB_BITS             # 252
MOB_OFFSET = TERRAIN_DIM                       # 1071
PLAYER_DIM = 22
PLAYER_OFFSET = MOB_OFFSET + MOB_DIM           # 1323
REWARD_COORD = PLAYER_OFFSET + PLAYER_DIM      # 1345
DONE_COORD = REWARD_COORD + 1                  # 1346
NUM_ACTIONS = 17


def _grid_channel(coord, val):
    """Map a grid coordinate to its translation-invariant channel key, or None."""
    if coord < MOB_OFFSET:
        return (0, coord % TERRAIN_CLASSES, val)
    if coord < PLAYER_OFFSET:
        return (1, (coord - MOB_OFFSET) % MOB_BITS, val)
    return None


def _stationary_events(block):
    """Vectorized extraction of per-coordinate changes on stationary transitions.

    Returns:
        stationary: bool array (N,)
        before_player_q: int16 array (N, 22)
        reward_q: int16 array (N,)
        events: tuple of 1D int32 arrays (rows, actions, coords, vals)
    """
    action = block['action'].astype(np.int32)
    delta_xy = block['delta']
    stationary = ((action == 0) | (action > 4)) & ~(delta_xy != 0).any(1)

    bt = block['root_terrain'][:, -1]
    at = block['terrain']
    bm = block['root_mob'][:, -1]
    am = block['mob']
    bp_q = np.rint(10.0 * block['root_player'][:, -1, :PLAYER_DIM]).astype(np.int16)
    ap_q = np.rint(10.0 * block['player'][:, :PLAYER_DIM]).astype(np.int16)
    rw_q = np.rint(block['reward']).astype(np.int16)
    dn = block['done'].astype(bool)

    stat_rows = np.flatnonzero(stationary)
    if len(stat_rows) == 0:
        empty = np.empty(0, dtype=np.int32)
        return stationary, bp_q, rw_q, (empty, empty, empty, empty)

    out_r, out_a, out_c, out_v = [], [], [], []
    stat_act = action[stat_rows]

    # 1. Terrain one-hot diff (only on non-terminal steps; terminal obs precedes reset,
    #    still valid, so include all stationary steps identically to RolloutIndex).
    bt_s, at_s = bt[stat_rows], at[stat_rows]
    ti, tc = np.nonzero(bt_s != at_s)
    if len(ti):
        r = stat_rows[ti].astype(np.int32)
        a = stat_act[ti].astype(np.int32)
        c_old = (tc * TERRAIN_CLASSES + bt_s[ti, tc]).astype(np.int32)
        c_new = (tc * TERRAIN_CLASSES + at_s[ti, tc]).astype(np.int32)
        out_r.extend((r, r))
        out_a.extend((a, a))
        out_c.extend((c_old, c_new))
        out_v.extend((np.full(len(ti), -1, np.int32), np.ones(len(ti), np.int32)))

    # 2. Mob 4-bit diff
    bm_s, am_s = bm[stat_rows], am[stat_rows]
    xor = bm_s ^ am_s
    if xor.any():
        for bit in range(MOB_BITS):
            mi, mc = np.nonzero((xor >> bit) & 1)
            if len(mi):
                r = stat_rows[mi].astype(np.int32)
                a = stat_act[mi].astype(np.int32)
                c = (MOB_OFFSET + mc * MOB_BITS + bit).astype(np.int32)
                v = np.where((am_s[mi, mc] >> bit) & 1, 1, -1).astype(np.int32)
                out_r.append(r)
                out_a.append(a)
                out_c.append(c)
                out_v.append(v)

    # 3. Player 22-dim diff (10x quantized)
    dp_s = ap_q[stat_rows] - bp_q[stat_rows]
    pi, pj = np.nonzero(dp_s)
    if len(pi):
        out_r.append(stat_rows[pi].astype(np.int32))
        out_a.append(stat_act[pi].astype(np.int32))
        out_c.append((PLAYER_OFFSET + pj).astype(np.int32))
        out_v.append(dp_s[pi, pj].astype(np.int32))

    # 4. Reward spike (rounded to integer so +/-0.1 health ticks vanish, +1/-4 spikes stay)
    rw_s = rw_q[stat_rows]
    ri = np.flatnonzero(rw_s)
    if len(ri):
        out_r.append(stat_rows[ri].astype(np.int32))
        out_a.append(stat_act[ri].astype(np.int32))
        out_c.append(np.full(len(ri), REWARD_COORD, np.int32))
        out_v.append(rw_s[ri].astype(np.int32))

    # 5. Terminal (done) flag
    di = np.flatnonzero(dn[stat_rows])
    if len(di):
        out_r.append(stat_rows[di].astype(np.int32))
        out_a.append(stat_act[di].astype(np.int32))
        out_c.append(np.full(len(di), DONE_COORD, np.int32))
        out_v.append(np.ones(len(di), np.int32))

    if not out_r:
        empty = np.empty(0, dtype=np.int32)
        return stationary, bp_q, rw_q, (empty, empty, empty, empty)
    return (
        stationary,
        bp_q,
        rw_q,
        (
            np.concatenate(out_r),
            np.concatenate(out_a),
            np.concatenate(out_c),
            np.concatenate(out_v),
        ),
    )


def _coord_fired_on_candidates(block, bp_q, rw_q, rows, coord, val):
    """Vectorized check of whether (coord, val) fired on candidate rows in `block`."""
    if coord < MOB_OFFSET:
        cell, tile = divmod(coord, TERRAIN_CLASSES)
        bt = block['root_terrain'][rows, -1, cell]
        at = block['terrain'][rows, cell]
        changed = bt != at
        return changed & (at == tile if val > 0 else bt == tile)
    if coord < PLAYER_OFFSET:
        cell, bit = divmod(coord - MOB_OFFSET, MOB_BITS)
        b_bit = (block['root_mob'][rows, -1, cell] >> bit) & 1
        a_bit = (block['mob'][rows, cell] >> bit) & 1
        return (a_bit.astype(np.int8) - b_bit.astype(np.int8)) == val
    if coord < REWARD_COORD:
        j = coord - PLAYER_OFFSET
        ap_q = np.rint(10.0 * block['player'][rows, j]).astype(np.int16)
        return (ap_q - bp_q[rows, j]) == val
    if coord == REWARD_COORD:
        return rw_q[rows] == val
    return block['done'][rows].astype(np.int32) == val


class ActionLiftRolloutIndex:
    """Compact per-rollout index for stationary coordinate-diff folders."""
    def __init__(self, block, episodes):
        self.episodes = episodes
        self.action = block['action'].astype(np.int32)
        stationary, bp_q, rw_q, (ev_r, ev_a, ev_c, ev_v) = _stationary_events(block)
        self.before_player_q = bp_q
        self.reward_q = rw_q
        self.stationary_count = int(stationary.sum())

        # Per-action stationary attempt pools
        self.attempts = {}
        self.action_counts = np.zeros(NUM_ACTIONS, dtype=np.int64)
        stat_idx = np.flatnonzero(stationary)
        if len(stat_idx):
            acts = self.action[stat_idx]
            for a in np.unique(acts):
                a_int = int(a)
                pool = stat_idx[acts == a_int]
                self.attempts[a_int] = pool
                self.action_counts[a_int] = len(pool)

        # Group events by (action, coord, val) using fast structured sorting
        self.groups = {}
        if len(ev_r):
            # Pack (a, c, v_shifted) into a single int64 key for O(M log M) grouping
            v_shift = (ev_v.astype(np.int64) + 32768) & 0xFFFF
            packed = (ev_a.astype(np.int64) << 32) | (ev_c.astype(np.int64) << 16) | v_shift
            order = np.argsort(packed, kind='mergesort')
            p_sorted = packed[order]
            r_sorted = ev_r[order]
            splits = np.flatnonzero(np.diff(p_sorted)) + 1
            starts = np.concatenate(([0], splits))
            ends = np.concatenate((splits, [len(p_sorted)]))
            for s, e in zip(starts, ends):
                key_int = int(p_sorted[s])
                a = key_int >> 32
                c = (key_int >> 16) & 0xFFFF
                v = (key_int & 0xFFFF) - 32768
                self.groups[(a, c, v)] = r_sorted[s:e]


class ActionLiftZipfReplay:
    """Online replay with zero-prior Action-Lift + Spatial-Lift Zipf sampling,
    Jaccard twin deduplication, persistent rare reservoir, and learning progress."""

    def __init__(
        self,
        rollouts,
        lanes,
        seed,
        *,
        min_effect_episodes=2,
        min_action_lift=5.0,
        min_action_z=3.0,
        min_spatial_lift=4.0,
        min_spatial_z=3.0,
        jaccard_threshold=0.85,
        reservoir_cap=32,
        stat_decay=0.998,
        zipf_smooth=3.0,
        lp_floor=0.15,
        lp_fast_decay=0.85,
        lp_slow_decay=0.98,
        lp_warmup_draws=8,
        candidate_pool=64,
    ):
        self.capacity = int(rollouts)
        self.min_effect_episodes = int(min_effect_episodes)
        self.min_action_lift = float(min_action_lift)
        self.min_action_z = float(min_action_z)
        self.min_spatial_lift = float(min_spatial_lift)
        self.min_spatial_z = float(min_spatial_z)
        self.jaccard_threshold = float(jaccard_threshold)
        self.reservoir_cap = int(reservoir_cap)
        self.stat_decay = float(stat_decay)
        self.zipf_smooth = float(zipf_smooth)
        self.lp_floor = float(lp_floor)
        self.lp_fast_decay = float(lp_fast_decay)
        self.lp_slow_decay = float(lp_slow_decay)
        self.lp_warmup_draws = int(lp_warmup_draws)
        self.candidate_pool = int(candidate_pool)

        self.rng = np.random.default_rng(seed)
        self.episode = np.arange(lanes, dtype=np.int64)
        self.blocks = []
        self.rollouts_seen = 0

        # Online decayed statistics for Action-Lift & Spatial-Lift
        self.total_stat = 0.0
        self.act_count = np.zeros(NUM_ACTIONS, dtype=np.float64)
        self.folder_count = defaultdict(float)
        self.coord_count = defaultdict(float)
        self.chan_act_count = defaultdict(float)

        # Cumulative distinct episode counts (exact per rollout, deduplicated across adjacent rollouts via last_ep)
        self.folder_ep_count = defaultdict(int)
        self._folder_recent_eps = defaultdict(set)  # bounded to last ~2*capacity rollouts

        # Persistent rare-folder reservoir: fk -> list of (ep_id, sample_dict, before_player_q)
        self.reservoir = {}
        self.reservoir_seen = defaultdict(int)

        # Learning progress state per folder
        self.lp_fast = {}
        self.lp_slow = {}
        self.lp_draws = defaultdict(int)

        # Cached active folders and diagnostics
        self.active_folders = []
        self.last_stats = {}

    def _decay_stats(self):
        d = self.stat_decay
        if d >= 1.0 or self.rollouts_seen == 0:
            return
        self.total_stat *= d
        self.act_count *= d
        # Periodically prune negligible decayed entries to bound dict size
        prune = (self.rollouts_seen % 50 == 0)
        for tbl in (self.folder_count, self.coord_count, self.chan_act_count):
            dead = []
            for k, v in tbl.items():
                nv = v * d
                if prune and nv < 1e-3:
                    dead.append(k)
                else:
                    tbl[k] = nv
            for k in dead:
                del tbl[k]

    def _maybe_store_reservoir(self, fk, block, ix, rows):
        """Insert up to 1 transition per distinct episode into the rare reservoir."""
        if self.reservoir_cap <= 0:
            return
        a, coord, val = fk
        # Gate reservoir insertion so random outer mobs never bloat memory:
        # Always allow player/reward/done coords; for grid coords require provisional
        # Action-Lift AND Spatial-Lift before saving into the persistent reservoir.
        if coord < PLAYER_OFFSET:
            c_a = self.folder_count[fk]
            if c_a < 2.0:
                return
            n_a = self.act_count[a]
            n_other = max(1.0, self.total_stat - n_a)
            c_other = max(0.0, self.coord_count[(coord, val)] - c_a)
            p_a = c_a / max(1.0, n_a)
            p_other = (c_other + 0.5) / (n_other + 1.0)
            if p_a / p_other < self.min_action_lift:
                return
            ch = _grid_channel(coord, val)
            ch_tot = self.chan_act_count.get((a, ch), c_a)
            sp_exp = (ch_tot + 10.0) / float(TERRAIN_CELLS)
            if c_a / sp_exp < self.min_spatial_lift:
                return
        res = self.reservoir.get(fk)
        if res is None:
            res = []
            self.reservoir[fk] = res
        existing_eps = {item[0] for item in res}
        # Pick at most 2 new episodes from this rollout per folder to keep add() O(1)
        if len(rows) == 1:
            pairs_iter = ((int(ix.episodes[rows[0]]), 0),)
        else:
            ep_ids = ix.episodes[rows]
            uniq_eps, first_pos = np.unique(ep_ids, return_index=True)
            pairs_iter = tuple(zip(uniq_eps[:2].tolist(), first_pos[:2].tolist()))
        for ep_int, pos in pairs_iter:
            if ep_int in existing_eps:
                continue
            r = int(rows[pos])
            self.reservoir_seen[fk] += 1
            seen = self.reservoir_seen[fk]
            if len(res) < self.reservoir_cap:
                sample = {k: v[r].copy() for k, v in block.items()}
                res.append((ep_int, sample, ix.before_player_q[r].copy()))
                existing_eps.add(ep_int)
            else:
                slot = int(self.rng.integers(seen))
                if slot < self.reservoir_cap:
                    sample = {k: v[r].copy() for k, v in block.items()}
                    res[slot] = (ep_int, sample, ix.before_player_q[r].copy())
                    existing_eps.add(ep_int)

    def _prune_reservoir(self):
        """Evict any grid folders from reservoir that no longer clear a relaxed lift check."""
        dead = []
        for fk in self.reservoir:
            a, coord, val = fk
            if coord >= PLAYER_OFFSET:
                continue
            c_a = self.folder_count.get(fk, 0.0)
            n_a = self.act_count[a]
            if c_a < 1.0 or n_a <= 0.0:
                dead.append(fk)
                continue
            n_other = max(1.0, self.total_stat - n_a)
            c_other = max(0.0, self.coord_count.get((coord, val), c_a) - c_a)
            if (c_a / n_a) / ((c_other + 0.5) / (n_other + 1.0)) < 3.0:
                dead.append(fk)
        for fk in dead:
            del self.reservoir[fk]

    def add(self, rollout):
        done = rollout['done']
        lanes = done.shape[1]
        episodes = self.episode + lanes * (done.cumsum(0) - done)
        self.episode += lanes * done.sum(0)
        block = {k: np.asarray(v).reshape(-1, *v.shape[2:]) for k, v in rollout.items()}
        ix = ActionLiftRolloutIndex(block, episodes.ravel())

        self._decay_stats()
        self.rollouts_seen += 1
        self.total_stat += ix.stationary_count
        self.act_count += ix.action_counts

        min_live_ep = int(episodes.min()) - lanes * (self.capacity + 2)
        ep_arr = ix.episodes
        prune_recent = (self.rollouts_seen % 16 == 0)
        for fk, rows in ix.groups.items():
            a, coord, val = fk
            n_rows = len(rows)
            cnt = float(n_rows)
            self.folder_count[fk] += cnt
            self.coord_count[(coord, val)] += cnt
            ch = _grid_channel(coord, val)
            if ch is not None:
                self.chan_act_count[(a, ch)] += cnt

            # Track distinct episode count accurately across rollout boundaries
            recent = self._folder_recent_eps[fk]
            if prune_recent and len(recent) > 64:
                recent = {e for e in recent if e >= min_live_ep}
                self._folder_recent_eps[fk] = recent
            if n_rows == 1:
                ep_int = int(ep_arr[rows[0]])
                if ep_int not in recent:
                    recent.add(ep_int)
                    self.folder_ep_count[fk] += 1
            else:
                added = 0
                for ep_int in set(ep_arr[rows].tolist()):
                    if ep_int not in recent:
                        recent.add(ep_int)
                        added += 1
                if added:
                    self.folder_ep_count[fk] += added

            self._maybe_store_reservoir(fk, block, ix, rows)

        if self.rollouts_seen % 50 == 0:
            self._prune_reservoir()

        self.blocks.append((block, ix))
        if len(self.blocks) > self.capacity:
            self.blocks.pop(0)

    def _select_active_folders(self):
        """Return deduplicated list of (fk, ring_members, has_reservoir, weight)."""
        # First filter by Action-Lift + Spatial-Lift using compact running stats,
        # BEFORE touching per-block row lists (skips ~98% of noisy mob folders!).
        kept = []
        total_stat = self.total_stat
        act_count = self.act_count
        coord_count = self.coord_count
        chan_act = self.chan_act_count
        min_ep = self.min_effect_episodes
        min_al, min_az = self.min_action_lift, self.min_action_z
        min_sl, min_sz = self.min_spatial_lift, self.min_spatial_z
        inv_cells = 1.0 / float(TERRAIN_CELLS)

        for fk, c_a in self.folder_count.items():
            if c_a <= 0.0:
                continue
            n_ep = self.folder_ep_count[fk]
            if n_ep < min_ep:
                continue
            a, coord, val = fk
            n_a = act_count[a]
            if n_a <= 0.0:
                continue
            n_other = max(1.0, total_stat - n_a)
            c_other = max(0.0, coord_count.get((coord, val), c_a) - c_a)
            p_a = c_a / n_a
            p_other = (c_other + 0.5) / (n_other + 1.0)
            if p_a / p_other < min_al:
                continue
            exp = n_a * p_other
            if (c_a - exp) / np.sqrt(max(1e-9, exp * (1.0 - min(0.99, p_other)))) < min_az:
                continue
            if coord < PLAYER_OFFSET:
                ch = _grid_channel(coord, val)
                ch_tot = chan_act.get((a, ch), c_a)
                sp_exp = (ch_tot + 10.0) * inv_cells
                if c_a / sp_exp < min_sl or (c_a - sp_exp) / np.sqrt(max(1e-9, sp_exp)) < min_sz:
                    continue
            kept.append((fk, c_a, n_ep))

        # Only gather ring_members for the ~100 kept folders (not all 6,000+ raw folders!)
        ring_members = {}
        kept_live = []
        for fk, c_a, n_ep in kept:
            rm = [(b, ix.groups[fk]) for b, (_, ix) in enumerate(self.blocks) if fk in ix.groups]
            has_res = bool(self.reservoir.get(fk))
            if rm or has_res:
                if rm:
                    ring_members[fk] = rm
                kept_live.append((fk, c_a, n_ep, has_res))

        # Jaccard twin deduplication on ring transitions (fast per-action check)
        size = len(self.blocks[0][0]['done'])
        by_act = defaultdict(list)
        for fk, c_a, n_ep, has_res in kept_live:
            by_act[fk[0]].append((fk, c_a, n_ep, has_res))

        dedup = []
        merged_twins = 0
        for a, items in by_act.items():
            # Prefer player/reward/done coords over grid coords as representatives
            items.sort(key=lambda x: (0 if x[0][1] >= PLAYER_OFFSET else 1, -x[1]))
            reps = []
            for fk, c_a, n_ep, has_res in items:
                rm = ring_members.get(fk)
                if rm:
                    flat_ids = np.concatenate([rows + b * size for b, rows in rm])
                    s1 = set(flat_ids.tolist())
                else:
                    s1 = None
                is_dup = False
                if s1:
                    for _, s2 in reps:
                        if s2:
                            inter = len(s1 & s2)
                            if inter / max(1, len(s1 | s2)) >= self.jaccard_threshold:
                                is_dup = True
                                merged_twins += 1
                                break
                if not is_dup:
                    reps.append((fk, s1))
                    dedup.append((fk, n_ep, rm, has_res))

        # Compute Learning Progress multiplier + smoothed Zipf weights
        pos_lps = []
        raw_lps = {}
        for fk, _, _, _ in dedup:
            if self.lp_draws[fk] >= self.lp_warmup_draws and fk in self.lp_fast:
                lp = max(0.0, self.lp_slow[fk] - self.lp_fast[fk])
                raw_lps[fk] = lp
                if lp > 1e-6:
                    pos_lps.append(lp)
        lp_scale = float(np.median(pos_lps)) if pos_lps else 1.0

        folders, weights = [], []
        for fk, n_ep, rm, has_res in dedup:
            rarity = 1.0 / np.sqrt(n_ep + self.zipf_smooth)
            if fk in raw_lps:
                lp_mult = self.lp_floor + min(2.0, raw_lps[fk] / max(1e-6, lp_scale))
            else:
                lp_mult = self.lp_floor + 1.0
            folders.append((fk, rm, has_res))
            weights.append(rarity * lp_mult)

        self.active_folders = [f[0] for f in folders]
        n_grid_t = sum(1 for fk in self.active_folders if fk[1] < MOB_OFFSET)
        n_grid_m = sum(1 for fk in self.active_folders if MOB_OFFSET <= fk[1] < PLAYER_OFFSET)
        n_player = sum(1 for fk in self.active_folders if PLAYER_OFFSET <= fk[1] < REWARD_COORD)
        n_rw_dn = sum(1 for fk in self.active_folders if fk[1] >= REWARD_COORD)
        self.last_stats = dict(
            zipf_active_folders=len(folders),
            zipf_merged_twins=merged_twins,
            zipf_terrain_folders=n_grid_t,
            zipf_mob_folders=n_grid_m,
            zipf_player_folders=n_player,
            zipf_reward_done_folders=n_rw_dn,
            zipf_reservoir_folders=len(self.reservoir),
        )
        return folders, np.asarray(weights, dtype=np.float64)

    def update_losses(self, pair_folders, per_item_losses):
        """Update per-folder fast/slow loss EMAs from the world model's batch losses."""
        if not pair_folders:
            return
        losses = np.asarray(per_item_losses, dtype=np.float64)
        for u, j, fk in pair_folders:
            # Average loss of the (positive, negative) pair in slots 2*j, 2*j+1
            pair_loss = 0.5 * (float(losses[u, 2 * j]) + float(losses[u, 2 * j + 1]))
            if not np.isfinite(pair_loss):
                continue
            self.lp_draws[fk] += 1
            if fk not in self.lp_fast:
                self.lp_fast[fk] = pair_loss
                self.lp_slow[fk] = pair_loss
            else:
                self.lp_fast[fk] = self.lp_fast_decay * self.lp_fast[fk] + (1.0 - self.lp_fast_decay) * pair_loss
                self.lp_slow[fk] = self.lp_slow_decay * self.lp_slow[fk] + (1.0 - self.lp_slow_decay) * pair_loss

    def sample(self, batch, updates):
        rng = self.rng
        size = len(self.blocks[0][0]['done'])
        total_ring = len(self.blocks) * size
        rows = rng.integers(total_ring, size=(updates, batch))

        # Per-action attempt pools across the live ring
        attempts = defaultdict(list)
        for b, (_, ix) in enumerate(self.blocks):
            for a, pool in ix.attempts.items():
                attempts[a].append(pool + b * size)
        attempts = {a: np.concatenate(v) for a, v in attempts.items()}

        folders, weights = self._select_active_folders()
        pairs = 0
        reservoir_draws = 0
        pair_folders = []
        # Optional overrides for positive slots drawn from persistent reservoir:
        # (u, slot_idx) -> sample_dict
        reservoir_overrides = {}

        if folders and weights.sum() > 0:
            probs = weights / weights.sum()
            n_pairs = batch // 8
            choices = rng.choice(len(folders), size=(updates, n_pairs), p=probs)
            for u, choice in enumerate(choices):
                for j, g in enumerate(choice):
                    fk, rm, has_res = folders[int(g)]
                    act, coord, val = fk
                    pool = attempts.get(act)
                    if pool is None or len(pool) == 0:
                        continue

                    # Pick positive example: from ring if available (or 50/50 with reservoir
                    # when ring has few occurrences), else from persistent reservoir.
                    use_res = (not rm) or (has_res and len(rm) == 1 and len(rm[0][1]) <= 2 and rng.random() < 0.5)
                    if use_res:
                        res_list = self.reservoir[fk]
                        pos_ep, pos_sample, pos_bp_q = res_list[int(rng.integers(len(res_list)))]
                        pos_bt = pos_sample['root_terrain'][-1]
                        pos_bm = pos_sample['root_mob'][-1]
                        pos_global = None
                    else:
                        # Uniformly pick a block-entry weighted by its episode diversity (pick random block then row)
                        b_pos, r_arr = rm[int(rng.integers(len(rm)))]
                        i_pos = int(r_arr[int(rng.integers(len(r_arr)))])
                        pos_block, pos_ix = self.blocks[b_pos]
                        pos_ep = int(pos_ix.episodes[i_pos])
                        pos_bp_q = pos_ix.before_player_q[i_pos]
                        pos_bt = pos_block['root_terrain'][i_pos, -1]
                        pos_bm = pos_block['root_mob'][i_pos, -1]
                        pos_global = b_pos * size + i_pos

                    # Vectorized near-miss search across random subset of same-action attempts
                    k_sub = min(self.candidate_pool, len(pool))
                    subset = rng.choice(pool, k_sub, replace=False)
                    best_dist = None
                    best_cands = []
                    # Group candidates by block so all checks are vectorized NumPy
                    blk_ids = subset // size
                    loc_ids = subset % size
                    for b_c in np.unique(blk_ids):
                        b_c = int(b_c)
                        mask_b = blk_ids == b_c
                        c_rows = loc_ids[mask_b]
                        c_glob = subset[mask_b]
                        c_block, c_ix = self.blocks[b_c]

                        valid = c_ix.episodes[c_rows] != pos_ep
                        if not valid.any():
                            continue
                        c_rows = c_rows[valid]
                        c_glob = c_glob[valid]

                        fired = _coord_fired_on_candidates(
                            c_block, c_ix.before_player_q, c_ix.reward_q, c_rows, coord, val
                        )
                        keep = ~fired
                        if not keep.any():
                            continue
                        c_rows = c_rows[keep]
                        c_glob = c_glob[keep]

                        # Before-state similarity (zero 3x3 / slot priors):
                        # player L1 + terrain Hamming + exact match on the changed grid cell if applicable
                        p_dist = np.abs(c_ix.before_player_q[c_rows] - pos_bp_q).sum(axis=1, dtype=np.int32)
                        c_bt = c_block['root_terrain'][c_rows, -1]
                        t_dist = np.count_nonzero(c_bt != pos_bt, axis=1).astype(np.int32)
                        dist = 2 * p_dist + t_dist
                        if coord < MOB_OFFSET:
                            cell = coord // TERRAIN_CLASSES
                            dist = dist + 1000 * (c_bt[:, cell] != pos_bt[cell]).astype(np.int32)
                        elif coord < PLAYER_OFFSET:
                            cell = (coord - MOB_OFFSET) // MOB_BITS
                            c_bm = c_block['root_mob'][c_rows, -1]
                            dist = dist + 1000 * (c_bm[:, cell] != pos_bm[cell]).astype(np.int32)

                        min_d = int(dist.min())
                        if best_dist is None or min_d < best_dist:
                            best_dist = min_d
                            best_cands = c_glob[dist == min_d].tolist()
                        elif min_d == best_dist:
                            best_cands.extend(c_glob[dist == min_d].tolist())

                    if best_cands:
                        miss = int(best_cands[int(rng.integers(len(best_cands)))])
                        if pos_global is not None:
                            rows[u, 2 * j] = pos_global
                        else:
                            reservoir_overrides[(u, 2 * j)] = pos_sample
                            reservoir_draws += 1
                        rows[u, 2 * j + 1] = miss
                        pairs += 1
                        pair_folders.append((u, j, fk))

        self.last_stats['zipf_reservoir_draws'] = reservoir_draws
        flat = rows.ravel()
        batch_data = {}
        for k, exemplar in self.blocks[0][0].items():
            arr = np.empty((len(flat), *exemplar.shape[1:]), exemplar.dtype)
            for b, (block, _) in enumerate(self.blocks):
                mask = flat // size == b
                if mask.any():
                    arr[mask] = block[k][flat[mask] % size]
            arr = arr.reshape(updates, batch, *arr.shape[1:])
            if reservoir_overrides:
                for (u, slot), sample in reservoir_overrides.items():
                    arr[u, slot] = sample[k]
            batch_data[k] = arr
        return batch_data, pairs, pair_folders
