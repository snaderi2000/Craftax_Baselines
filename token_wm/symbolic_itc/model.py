"""Action-conditioned, block-causal world model for the Classic symbolic observation."""
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from flax import linen as nn
import optax

from .correspondence import apply_rotary_pos_emb, decode_grid

HEIGHT, WIDTH = 7, 9
CELLS = HEIGHT * WIDTH
BLOCK = CELLS + 1  # The last token holds the player's scalars and chosen action.
GRID_SIZE = CELLS * 21
OBS_SIZE = GRID_SIZE + 22
MOTION_XY = jnp.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])


@dataclass(frozen=True)
class Config:
    width: int = 128
    heads: int = 4
    layers: int = 3
    predict_motion: bool = False
    predict_achievements: bool = False

    def __post_init__(self):
        if min(self.width, self.heads, self.layers) < 1 or self.width % (16 * self.heads):
            raise ValueError("Use positive dimensions and a head width divisible by 16 for 3D RoPE")


def split_observation(obs):
    grid = obs[..., :GRID_SIZE].reshape(*obs.shape[:-1], CELLS, 21)
    terrain = grid[..., :17].argmax(-1)
    entities = (grid[..., 17:].astype(jnp.int32) * jnp.array([1, 2, 4, 8])).sum(-1)
    return terrain, entities, obs[..., GRID_SIZE:OBS_SIZE]


def pack_observation(terrain, entities, player):
    bits = (entities[..., None] >> jnp.arange(4)) & 1
    grid = jnp.concatenate([jax.nn.one_hot(terrain, 17), bits], axis=-1)
    return jnp.concatenate([grid.reshape(*player.shape[:-1], GRID_SIZE), player], -1)


def rotary_angles(frames, head_dim):
    # Upstream time/x/y RoPE pair allocation and offsets, indexed on a 7×9 grid.
    cell = jnp.arange(CELLS)
    x = jnp.append(cell % WIDTH, WIDTH // 2)
    y = jnp.append(cell // WIDTH, HEIGHT // 2)
    time = 2 * jnp.arange(frames)[:, None] + (jnp.arange(BLOCK) == CELLS)
    coords = jnp.stack(jnp.broadcast_arrays(time, time+x, time+y), -1).reshape(-1, 3)
    units = head_dim // 16
    axes = jnp.array([1, 2] * (3 * units) + [0] * (2 * units))
    phase = coords[:, axes] * 10000.0 ** (-jnp.arange(0, head_dim, 2) / head_dim)
    phase = jnp.concatenate([phase, phase], -1)[None, :, None, :]
    return jnp.sin(phase), jnp.cos(phase)


class BlockAttention(nn.Module):
    cfg: Config

    @nn.compact
    def __call__(self, x, sin, cos, mask):
        dims = (self.cfg.heads, self.cfg.width // self.cfg.heads)
        z = nn.LayerNorm()(x)
        q, k, v = [nn.DenseGeneral(dims, name=n)(z) for n in ('query', 'key', 'value')]
        q = apply_rotary_pos_emb(q, sin, cos)
        k = apply_rotary_pos_emb(k, sin, cos)
        a = nn.dot_product_attention(q, k, v, mask=mask)
        x = x + nn.Dense(self.cfg.width)(a.reshape(x.shape))
        z = nn.gelu(nn.Dense(4 * self.cfg.width)(nn.LayerNorm()(x)))
        return x + nn.Dense(self.cfg.width)(z)


class SymbolicWorldModel(nn.Module):
    cfg: Config

    @nn.compact
    def __call__(self, obs, actions):
        """Predict s[t+1], r[t], done[t] from the prefix ending at (s[t], a[t])."""
        if obs.ndim != 3 or obs.shape[-1] != OBS_SIZE or actions.shape != obs.shape[:2]:
            raise ValueError("Expected [batch,time,1345] observations and [batch,time] actions")
        b, t = actions.shape
        w = self.cfg.width
        terrain, entities, player = split_observation(obs)
        cells = nn.Embed(17, w)(terrain) + nn.Embed(16, w)(entities)
        agent = nn.Dense(w)(player) + nn.Embed(17, w)(actions)
        x = jnp.concatenate([cells, agent[..., None, :]], -2)
        x = x + self.param('cell_position', nn.initializers.normal(.02), (BLOCK, w))
        x = x.reshape(b, t * BLOCK, w)
        frame = jnp.arange(t * BLOCK) // BLOCK
        mask = frame[:, None] >= frame[None, :]
        sin, cos = rotary_angles(t, w // self.cfg.heads)
        for _ in range(self.cfg.layers):
            x = BlockAttention(self.cfg)(x, sin, cos, mask)
        x = nn.LayerNorm()(x).reshape(b, t, BLOCK, w)
        cells, agent = x[:, :, :CELLS], x[:, :, -1]
        out = dict(terrain=nn.Dense(17, name='terrain_head')(cells), entities=nn.Dense(16, name='entities_head')(cells),
                   counts=nn.Dense(16 * 10, name='counts_head')(agent).reshape(b, t, 16, 10),
                   facing=nn.Dense(4, name='facing_head')(agent), light=nn.sigmoid(nn.Dense(1, name='light_head')(agent)[..., 0]),
                   sleep=nn.Dense(1, name='sleep_head')(agent)[..., 0], reward=nn.Dense(1, name='reward_head')(agent)[..., 0],
                   done=nn.Dense(1, name='done_head')(agent)[..., 0])
        if self.cfg.predict_motion:
            out['motion'] = nn.Dense(5, name='motion_head')(agent)
        if self.cfg.predict_achievements:
            out['achievements'] = nn.Dense(22, name='achievement_head')(agent)
        return out


def metrics(out, target):
    terrain, entities, player = split_observation(target['next_obs'])
    ce = optax.softmax_cross_entropy_with_integer_labels
    bce = optax.sigmoid_binary_cross_entropy
    losses = dict(terrain=ce(out['terrain'], terrain).mean(), entities=ce(out['entities'], entities).mean(),
                  counts=ce(out['counts'], jnp.rint(10 * player[..., :16]).astype(int)).mean(),
                  facing=ce(out['facing'], player[..., 16:20].argmax(-1)).mean(),
                  light=jnp.square(out['light'] - player[..., 20]).mean(),
                  sleep=bce(out['sleep'], player[..., 21]).mean(),
                  reward=optax.huber_loss(out['reward'], target['reward']).mean(),
                  done=bce(out['done'], target['done']).mean())
    if 'motion' in out:
        losses['motion'] = ce(out['motion'], target['motion']).mean()
    if 'achievements' in out:
        losses['achievements'] = bce(out['achievements'], target['achievements']).mean()
    return losses


def predict(model, params, obs, actions, key, *, itc=True, sample=True):
    """Predict a single successor per history. Both decoders use the same random proposals."""
    last = jax.tree.map(lambda x: x[:, -1], model.apply({'params': params}, obs, actions))
    keys = jax.random.split(key, 8)
    def scores(name, i):
        x = last[name]
        return x + jax.random.gumbel(keys[i], x.shape) if sample else x
    def binary(name, i):
        return jax.random.bernoulli(keys[i], nn.sigmoid(last[name])) if sample else last[name] > 0
    done = binary('done', 0)
    previous = split_observation(obs[:, -1])
    grids = []
    for i, name in enumerate(('terrain', 'entities')):
        logits = scores(name, i+1)
        proposal = logits.argmax(-1)
        grids.append(decode_grid(previous[i], logits, proposal, done) if itc else proposal)
    counts = scores('counts', 3).argmax(-1) / 10.
    facing = jax.nn.one_hot(scores('facing', 4).argmax(-1), 4)
    player = jnp.concatenate([counts, facing, last['light'][:, None], binary('sleep', 5)[:, None]], -1)
    step = dict(obs=pack_observation(*grids, player), done=done, reward=last['reward'])
    if 'motion' in last:
        step['delta_xy'] = MOTION_XY[scores('motion', 6).argmax(-1)]
    if 'achievements' in last:
        step['new_achievements'] = binary('achievements', 7)
    return step


def imagine(model, params, history, past_actions, actions, key, *, itc=True, sample=True):
    """Roll forward given B×H actions. History ends at the current observation.
    past_actions[:, i] led from history[:, i] to history[:, i+1].
    Terminated lanes stay absorbing. Returns batch-major B×H outputs.
    """
    if past_actions.shape != (history.shape[0], history.shape[1]-1):
        raise ValueError("Expected one fewer past action than context observations")
    if actions.ndim != 2 or actions.shape[0] != history.shape[0] or not actions.shape[1]:
        raise ValueError("Expected at least one future action per lane")

    def advance(carry, item):
        obs, past, ended = carry
        a, k = item
        act = jnp.concatenate([past, a[:, None]], 1)
        pred = predict(model, params, obs, act, k, itc=itc, sample=sample)
        pred['obs'] = jnp.where(ended[:, None], obs[:, -1], pred['obs'])
        pred['reward'] = jnp.where(ended, 0., pred['reward'])
        for field in ('delta_xy', 'new_achievements'):
            if field in pred:
                pred[field] = jnp.where(ended[:, None], 0, pred[field])
        pred['done'] = ended | pred['done']
        ctx = jnp.concatenate([obs[:, 1:], pred['obs'][:, None]], 1)
        return (ctx, act[:, 1:], pred['done']), pred

    init = history, past_actions, jnp.zeros(history.shape[0], bool)
    _, pred = jax.lax.scan(advance, init, (actions.T, jax.random.split(key, actions.shape[1])))
    return jax.tree.map(lambda x: x.swapaxes(0, 1), pred)
