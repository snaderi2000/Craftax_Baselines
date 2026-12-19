"""One-step full-value search, with a simulator or a frozen symbolic transformer."""
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile
import os

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn, serialization, struct
from wrappers import GymnaxWrapper

ACTIONS, CELLS, CONTEXT = 17, 63, 4
SHARDS = 800
MOTION = jnp.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])


@struct.dataclass
class HistoryState:
    env_state: object
    history: object


class PlanningHistory(GymnaxWrapper):
    """Keep real policy observations including previous action and odometry."""
    def reset(self, key, params):
        obs, state = self._env.reset(key, params)
        return obs, HistoryState(state, jnp.repeat(obs[None], CONTEXT, axis=0))

    def step(self, key, state, action, params):
        obs, nxt, reward, done, info = self._env.step(key, state.env_state, action, params)
        history = jnp.concatenate((state.history[1:], obs[None]))
        return obs, HistoryState(nxt, history), reward, done, info


class BranchTransformer(nn.Module):
    """Encode the same observed history once, then query it with 17 action embeddings."""
    @nn.compact
    def __call__(self, history, *, feature_actions=None):
        b = history.shape[0]
        width = 96
        rows = history[:, :, :1323].reshape(b, CONTEXT, 7, 189)
        rows = nn.Dense(width)(rows)
        player = nn.Dense(width)(history[:, :, 1323:])[:, :, None]
        tokens = jnp.concatenate((rows, player), axis=2).reshape(b, CONTEXT*8, width)
        tokens += self.param('position', nn.initializers.normal(.02), (CONTEXT*8, width))
        for _ in range(2):
            x = nn.LayerNorm()(tokens)
            tokens += nn.MultiHeadDotProductAttention(num_heads=4)(x, x)
            tokens += nn.Dense(width)(nn.gelu(nn.Dense(2*width)(nn.LayerNorm()(tokens))))
        actions = self.param('actions', nn.initializers.normal(.02), (ACTIONS, width))
        actions = jnp.broadcast_to(actions, (b,ACTIONS,width))
        x = actions + nn.MultiHeadDotProductAttention(num_heads=4)(actions, nn.LayerNorm()(tokens))
        x += nn.Dense(width)(nn.gelu(nn.Dense(2*width)(nn.LayerNorm()(x))))
        x = nn.LayerNorm()(x)
        if feature_actions is not None:
            return x[jnp.arange(b), feature_actions]
        def head(name, *shape):
            return nn.Dense(int(np.prod(shape)), name=name)(x).reshape(b,ACTIONS,*shape)
        return dict(terrain=head('terrain', CELLS,18), mob=head('mob',CELLS,17),
                    counts=head('counts',16,10), facing=head('facing',4), motion=head('motion',5),
                    light=nn.sigmoid(head('light',1)[...,0]), sleep=head('sleep',1)[...,0],
                    reward=head('reward',1)[...,0], done=head('done',1)[...,0])


def grid_codes(obs):
    grid = obs[..., :1323].reshape(*obs.shape[:-1], CELLS, 21)
    return (grid[...,:17].argmax(-1),
            (grid[...,17:].astype(jnp.int32)*jnp.array([1,2,4,8])).sum(-1))


def shifted(grid, motion):
    """The previous tile at target local (x,y) was at (x+dx,y+dy)."""
    xy = MOTION[motion]
    y = jnp.arange(CELLS)//9 + xy[...,1,None]
    x = jnp.arange(CELLS)%9 + xy[...,0,None]
    valid = (x>=0)&(x<9)&(y>=0)&(y<7)
    values = jnp.take_along_axis(grid[:,None,:], (9*y+x).clip(0,CELLS-1), axis=-1)
    return values, valid


def decode(output, history):
    motion = output['motion'].argmax(-1)
    grids = []
    for key, old, classes in zip(('terrain','mob'),grid_codes(history[:,-1]),(17,16)):
        previous, inside = shifted(old, motion)
        scores = output[key]
        copy = jnp.where(inside, scores[...,classes], -jnp.inf)
        new = scores[...,:classes]
        ids = jnp.where(copy>new.max(-1), previous, new.argmax(-1))
        grids.append(jax.nn.one_hot(ids,17) if key=='terrain' else (ids[...,None]>>jnp.arange(4))&1)
    grid = jnp.concatenate(grids,-1).reshape(history.shape[0],ACTIONS,1323)
    action = jnp.broadcast_to(jnp.eye(ACTIONS), (history.shape[0],ACTIONS,ACTIONS))
    obs = jnp.concatenate((grid, output['counts'].argmax(-1)/10,
                           jax.nn.one_hot(output['facing'].argmax(-1),4),output['light'][...,None],
                           (output['sleep']>0)[...,None], action, MOTION[motion]),axis=-1)
    return obs, output['reward'], output['done']>0


def oracle_branches(env, states, keys):
    def one(state, key):
        def step(action):
            obs, _, reward, done, _ = env.step(key,state,action,env.default_params)
            return obs, reward, done
        return jax.vmap(step)(jnp.arange(ACTIONS))
    return jax.vmap(one)(states,keys)


def make_branches(mode, env, model_path=None):
    if mode=='oracle':
        return lambda state, keys: oracle_branches(env, state.env_state, keys)
    if mode!='transformer':
        raise ValueError(mode)
    payload = serialization.msgpack_restore(Path(model_path).read_bytes())
    if payload['version']!=1: raise ValueError('Invalid branch model checkpoint')
    params = payload['params']
    net = BranchTransformer()
    def learned(state, keys):
        return decode(net.apply(params, state.history), state.history)
    return learned


def search_bonus(net, params, hidden, branches, gamma, weight):
    obs, reward, done = branches
    b, a, f = obs.shape
    carry = jnp.repeat(hidden,a,axis=0)
    _, _, value = net.apply(params,carry,(obs.reshape(1,b*a,f),jnp.zeros((1,b*a),bool)))
    value = jnp.where(done,0.,value.reshape(b,a))
    return bonus_from_values(reward,value,gamma,weight)


def bonus_from_values(reward, value, gamma, weight):
    """Combine one-step rewards and terminal-masked successor values for search."""
    center = lambda x: x-x.mean(axis=-1,keepdims=True)
    return 2*(center(reward) + jnp.clip(weight*gamma*center(value),-.5,.5))


def record_examples(directory, update, rollout, history, branches):
    """Save 64 disjoint lane histories every other update through update 1598."""
    def write(update, **fields):
        path=Path(directory)/f'root_{int(update):04d}.npz'
        path.parent.mkdir(parents=True,exist_ok=True)
        with NamedTemporaryFile(dir=path.parent) as f:
            np.savez_compressed(f, **fields)
            f.flush()
            os.link(f.name,path)
    def sample(_):
        obs,reward,done=(x[::4] for x in branches)
        root=history[::4]
        terrain,mob=grid_codes(obs)
        before_terrain,before_mob=grid_codes(root)
        fields=dict(terrain=terrain.astype(jnp.uint8),mob=mob.astype(jnp.uint8),
                    player=obs[...,1323:1345], delta=obs[...,-2:].astype(jnp.int8),
                    reward=reward, done=done, root_terrain=before_terrain.astype(jnp.uint8),
                    root_mob=before_mob.astype(jnp.uint8), root_player=root[...,1323:])
        jax.debug.callback(lambda u,d:write(u,**d),update,fields)
    jax.lax.cond((rollout==0)&(update%2==0)&(update<2*SHARDS),sample,lambda _:None,None)
