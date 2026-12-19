"""Start a configurable fraction of training episodes at verified pre-death states."""
from functools import partial
from pathlib import Path

from flax import serialization, struct
import jax
import jax.numpy as jnp
import numpy as np

from wrappers import GymnaxWrapper


@struct.dataclass
class RecoveryState:
    env_state: object
    recovery: jnp.ndarray
    first: jnp.ndarray


class RecoveryResetWrapper(GymnaxWrapper):
    def __init__(self, env, bank_path, probability):
        super().__init__(env)
        if not 0 < probability <= 1:
            raise ValueError('Recovery probability must be in (0,1]')
        self.probability = probability
        template = jax.eval_shape(lambda: env.reset(jax.random.PRNGKey(0),env.default_params))
        bank = serialization.from_bytes(template, Path(bank_path).read_bytes())
        self.size = bank[0].shape[0]
        if not self.size:
            raise ValueError('Empty recovery bank')
        for saved, expected in zip(jax.tree_util.tree_leaves(bank), jax.tree_util.tree_leaves(template)):
            if saved.shape != (self.size, *expected.shape) or saved.dtype != expected.dtype:
                raise ValueError('Recovery bank does not match environment observation/state schema')
        self.bank = jax.tree_util.tree_map(jnp.asarray,bank)

    @partial(jax.jit, static_argnums=(0,2))
    def reset(self,key,params=None):
        decision, index = jax.random.split(jax.random.fold_in(key,104))
        recovery = jax.random.bernoulli(decision,self.probability)
        slot = jax.random.randint(index,(),0,self.size)
        obs,state = jax.lax.cond(recovery,
            lambda: jax.tree_util.tree_map(lambda leaf: leaf[slot],self.bank),
            lambda: self._env.reset(key,params))
        return obs,RecoveryState(state,recovery,jnp.asarray(True))

    @partial(jax.jit, static_argnums=(0,4))
    def step(self,key,state,action,params=None):
        obs,next_state,reward,done,info = self._env.step(key,state.env_state,action,params)
        info=dict(info)
        info['practice/recovery_step']=state.recovery
        info['practice/start']=state.first
        info['practice/recovery_start']=state.recovery & state.first
        return obs,RecoveryState(next_state,state.recovery,jnp.asarray(False)),reward,done,info


@struct.dataclass
class SRUPracticeState:
    env_state: object
    first: jnp.ndarray
    practice: jnp.ndarray
    near: jnp.ndarray


class SRUPracticeReset(GymnaxWrapper):
    """Replay the source policy's pre-observation carry only at a sampled reset."""
    def __init__(self, env, config):
        super().__init__(env)
        self.width = config['LAYER_SIZE']
        self.probability = config['SRU_PRACTICE_PROBABILITY']
        self.weight = config['SRU_PRACTICE_WEIGHT']
        template = jax.eval_shape(lambda: env.reset(jax.random.PRNGKey(0), env.default_params))
        bank = serialization.from_bytes((*template, np.zeros(self.width,np.float32), False),
                                        Path(config['SRU_PRACTICE_BANK']).read_bytes())
        obs, state, hidden, near = bank
        n = len(near)
        if hidden.shape != (n,self.width) or near.shape != (n,) or near.dtype != np.bool_:
            raise ValueError('Invalid practice hidden state or labels')
        for x,expected in zip(jax.tree_util.tree_leaves((obs,state)),jax.tree_util.tree_leaves(template)):
            if x.shape != (n,*expected.shape) or x.dtype != expected.dtype:
                raise ValueError('Practice bank observation or state schema mismatch')
        ordinary, flagged = np.flatnonzero(~near), np.flatnonzero(near)
        if not len(ordinary) or not len(flagged) or self.weight < 1 or not 0 < self.probability <= 1:
            raise ValueError('Invalid practice distribution')
        self.bank = jax.tree_util.tree_map(jnp.asarray,(obs,state,hidden))
        self.ordinary = jnp.asarray(ordinary)
        self.flagged = jnp.asarray(flagged)
        self.near_probability = len(flagged)*self.weight/(len(ordinary)+len(flagged)*self.weight)

    def observation_space(self,params=None):
        from gymnax.environments import spaces
        dim = self._env.observation_space(params).shape[0]
        return spaces.Box(-jnp.inf,jnp.inf,(dim+self.width+1,),jnp.float32)

    def reset(self,key,params=None):
        decision,group,index = jax.random.split(jax.random.fold_in(key,179),3)
        practice = jax.random.bernoulli(decision,self.probability)
        near = jax.random.bernoulli(group,self.near_probability)
        slot = jax.lax.cond(near,lambda k:self.flagged[jax.random.randint(k,(),0,len(self.flagged))],
                            lambda k:self.ordinary[jax.random.randint(k,(),0,len(self.ordinary))],index)
        obs,state,h = jax.lax.cond(practice,lambda:jax.tree_util.tree_map(lambda x:x[slot],self.bank),
                                   lambda:(*self._env.reset(key,params),jnp.zeros(self.width,jnp.float32)))
        return jnp.concatenate((obs,h,practice[None])),SRUPracticeState(state,jnp.asarray(True),practice,practice&near)

    def step(self,key,state,action,params=None):
        obs,next_state,reward,done,info=self._env.step(key,state.env_state,action,params)
        info=dict(info)
        info.update({'practice/all_starts':state.first,'practice/bank_starts':state.first&state.practice,
                     'practice/near_starts':state.first&state.near})
        return (jnp.concatenate((obs,jnp.zeros(self.width+1,jnp.float32))),
                state.replace(env_state=next_state,first=jnp.asarray(False)),reward,done,info)
