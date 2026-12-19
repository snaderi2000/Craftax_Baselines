"""Single-episode PPO trace input. Sample contiguous windows, weighted by valid starts."""
import numpy as np
from .model import CELLS, GRID_SIZE, MOTION_XY, OBS_SIZE


def read_episode(path):
    with np.load(path, allow_pickle=False) as data:
        def field(short, long):
            return data[short if short in data else long]
        if 'terrain' in data:
            terrain, mobs, player = data['terrain'], data['mobs'], data['player']
            if terrain.shape != mobs.shape or terrain.ndim != 2 or terrain.shape[1] != CELLS or terrain.max() >= 17 or mobs.max() >= 16:
                raise ValueError(f'{path}: invalid compact grid tokens')
            terrain_channels = np.eye(17, dtype=np.float32)[terrain]
            mob_channels = ((mobs[..., None] >> np.arange(4, dtype=np.uint8)) & 1)
            grid = np.concatenate((terrain_channels, mob_channels), -1)
            obs = np.concatenate((grid.reshape(len(grid), GRID_SIZE), player), -1)
        else:
            obs = field('obs', 'observations')
        act = field('act', 'actions')
        reward = field('reward', 'rewards')
        done = data['done']
        extras = {k: data[k] for k in ('delta_xy', 'new_achievements') if k in data}
    n = len(act)
    if not n or obs.ndim != 2 or obs.shape[0] != n + 1 or obs.shape[1] < OBS_SIZE:
        raise ValueError(f'{path}: need T+1 symbolic observations and T transitions')
    if act.shape != (n,) or act.dtype.kind not in 'iu' or np.any((act < 0) | (act >= 17)):
        raise ValueError(f'{path}: invalid Classic action IDs')
    if reward.shape != (n,) or not np.isfinite(reward).all():
        raise ValueError(f'{path}: invalid transition rewards')
    if done.shape != (n,) or not np.isin(done, [0, 1]).all() or done[:-1].any():
        raise ValueError(f'{path}: split traces at every episode boundary')
    raw = obs[:, :OBS_SIZE]
    grid = raw[:, :GRID_SIZE].reshape(-1, CELLS, 21)
    s = raw[:, GRID_SIZE:]
    counts = 10*s[:, :16].astype(np.float32)
    if (not np.isin(grid, [0, 1]).all() or not (grid[..., :17].sum(-1) == 1).all()
            or not np.isfinite(s).all() or np.any(abs(counts-np.rint(counts)) > .02)
            or counts.min() < 0 or counts.max() > 9.02
            or not np.isin(s[:, 16:20], [0, 1]).all() or not (s[:, 16:20].sum(-1) == 1).all()
            or not np.all((s[:, 20] >= 0) & (s[:, 20] <= 1)) or not np.isin(s[:, 21], [0, 1]).all()):
        raise ValueError(f'{path}: invalid Classic symbolic observation')
    ep = dict(obs=raw.astype(np.float32), action=act.astype(np.int32),
              reward=reward.astype(np.float32), done=done.astype(bool))

    # The standalone motion wrapper appends the previous action and actual dx, dy.
    # Other wrapper layouts can supply an explicit per-transition delta_xy.
    if obs.shape[1] == 1364 and 'delta_xy' not in extras:
        suffix = obs[1:, OBS_SIZE:]
        if not np.array_equal(suffix[:, :17], np.eye(17)[act]):
            raise ValueError(f'{path}: successor motion suffix disagrees with the action')
        extras['delta_xy'] = suffix[:, -2:]
    if 'delta_xy' in extras:
        xy = extras['delta_xy']
        if xy.shape != (n, 2):
            raise ValueError(f'{path}: expected T×2 observed displacement')
        match = (xy[:, None, :] == np.asarray(MOTION_XY)).all(-1)
        if not match.any(-1).all():
            raise ValueError(f'{path}: invalid observed displacement')
        ep['motion'] = match.argmax(-1).astype(np.int32)
    if 'new_achievements' in extras:
        a = extras['new_achievements']
        if a.shape != (n, 22) or not np.isin(a, [0, 1]).all():
            raise ValueError(f'{path}: expected T×22 achievement unlock indicators')
        ep['achievements'] = a.astype(np.float32)
    return ep


def sample_windows(episodes, width, batch, rng):
    starts = np.array([max(0, len(e['action'])-width+1) for e in episodes])
    if width < 1 or batch < 1 or not starts.sum():
        raise ValueError('Need positive batch size and at least one episode long enough for the window')
    offsets = np.r_[0, np.cumsum(starts)]
    windows = []
    for index in rng.integers(offsets[-1], size=batch):
        i = np.searchsorted(offsets[1:], index, side='right')
        ep = episodes[i]
        first = index - offsets[i]
        window = {k: v[first:first+width] for k, v in ep.items()}
        window['next_obs'] = ep['obs'][first+1:first+width+1]
        windows.append(window)
    # Optional labels only when available throughout the input corpus.
    return {k: np.stack([w[k] for w in windows]) for k in windows[0]
            if k == 'next_obs' or all(k in ep for ep in episodes)}
