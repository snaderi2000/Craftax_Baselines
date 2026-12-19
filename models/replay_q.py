"""Sequence replay for recurrent-feature or raw-observation action values."""
from typing import NamedTuple

import flax.linen as nn
from flax.core import copy
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import optax


def raw_observation(obs):
    from symbolic_motion_inputs import BASE_OBSERVATION_SIZE
    if obs.shape[-1] < BASE_OBSERVATION_SIZE:
        raise ValueError('Q requires the full Classic symbolic observation')
    return obs[..., :BASE_OBSERVATION_SIZE]


ATOM_COUNT = 51
MIN_RETURN = -6.
MAX_RETURN = 24.


def support():
    return jnp.linspace(MIN_RETURN, MAX_RETURN, ATOM_COUNT)


def project_returns(probabilities, reward, done, gamma):
    """Split each shifted atom between its two neighboring support points."""
    shifted = reward[..., None] + (gamma * ~done[..., None]) * support()
    position = jnp.clip((shifted - MIN_RETURN) * ((ATOM_COUNT - 1) / (MAX_RETURN - MIN_RETURN)),
                        0., ATOM_COUNT - 1)
    lower = jnp.floor(position).astype(jnp.int32)
    fraction = position - lower
    # Separate row offsets ensure a terminal or clipped atom keeps its full mass.
    offset = jnp.arange(reward.size).reshape(reward.shape + (1,)) * ATOM_COUNT
    mass = jnp.zeros(reward.size * ATOM_COUNT, dtype=probabilities.dtype)
    mass = mass.at[offset + lower].add(probabilities * (1. - fraction))
    mass = mass.at[offset + jnp.minimum(lower + 1, ATOM_COUNT - 1)].add(probabilities * fraction)
    return mass.reshape(probabilities.shape)


def action_logits(logits, actions):
    return jnp.take_along_axis(logits, actions[..., None, None], axis=-2)[..., 0, :]


class ActionValues(nn.Module):
    actions: int
    categorical: bool = False

    @nn.compact
    def __call__(self, features, *, return_logits=False):
        if self.categorical:
            hidden = nn.relu(nn.Dense(128)(features))
            logits = nn.Dense(self.actions * ATOM_COUNT)(hidden)
            logits = logits.reshape((*features.shape[:-1], self.actions, ATOM_COUNT))
            if return_logits:
                return logits
            return (jax.nn.softmax(logits, axis=-1) * support()).sum(axis=-1)
        return nn.Dense(self.actions)(nn.relu(nn.Dense(128)(features)))


class QTrainState(TrainState):
    target_q: dict
    q_optimizer: tuple


optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adam(3e-4))


class Sequences(NamedTuple):
    obs: jnp.ndarray
    reset: jnp.ndarray
    action: jnp.ndarray
    reward: jnp.ndarray
    carry: jnp.ndarray


def empty_buffer(cfg, obs):
    # Sequence-major ring. Float16 preserves the symbolic observations to
    # observation precision for categorical features and compresses the vitals.
    n, t = 4096, cfg['NUM_STEPS']
    raw = cfg.get('Q_REPLAY_INPUT') == 'raw'
    obs_width = raw_observation(obs).shape[-1] if raw else obs.shape[-1]
    sequences = Sequences(jnp.zeros((n,t+1,obs_width),jnp.float32 if raw else jnp.float16),
                          jnp.zeros((n,t+1),bool), jnp.zeros((n,t),jnp.uint8),
                          jnp.zeros((n,t)), jnp.zeros((n,0 if raw else cfg['LAYER_SIZE'])))
    return sequences, jnp.zeros(n), jnp.int32(0)


def targets(online_next, target_next, reward, done, gamma):
    best = online_next.argmax(axis=-1, keepdims=True)
    continuation = jnp.take_along_axis(target_next,best,axis=-1)[...,0]
    return reward + gamma * jnp.where(done, 0., continuation)


def update(state, ring, network, cfg, traj, last_obs, last_done, initial_carry, key):
    data, priorities, cursor = ring
    size = priorities.shape[0]
    n = last_obs.shape[0]
    raw = cfg.get('Q_REPLAY_INPUT') == 'raw'
    observations = jnp.concatenate((traj.obs,last_obs[None])).swapaxes(0,1)
    observations = raw_observation(observations) if raw else observations.astype(jnp.float16)
    fresh = Sequences(observations,
                      jnp.concatenate((traj.done,last_done[None])).T,
                      traj.action.T.astype(jnp.uint8),traj.reward.T,initial_carry[:, :0] if raw else initial_carry)
    data = jax.tree.map(lambda buf,x:jax.lax.dynamic_update_slice_in_dim(buf,x,cursor,axis=0),
                        data,fresh)
    # Positive priority also identifies occupied slots. Newly collected windows
    # are sampled immediately; subsequent priorities come from their TD errors.
    priorities = jax.lax.dynamic_update_slice_in_dim(priorities,
                    1.+jnp.max(jnp.abs(fresh.reward),axis=1),cursor,axis=0)
    categorical = cfg.get('Q_REPLAY_DISTRIBUTION') == 'c51'
    head = ActionValues(17, categorical=categorical)

    def gradient_step(carry, subkey):
        q, target, opt, priority = carry
        recent_key, replay_key = jax.random.split(subkey)
        recent = cursor + jax.random.randint(recent_key,(16,),0,n)
        occupied = priority > 0
        uniform = occupied / occupied.sum()
        per = jnp.sqrt(priority)
        prob = .5 * uniform + .5 * per / per.sum()
        replay = jax.random.choice(replay_key,size,(16,),p=prob)
        ids = jnp.concatenate((recent,replay))
        weights = jnp.concatenate((jnp.ones(16),uniform[replay]/prob[replay]))
        batch = jax.tree.map(lambda x:x[ids],data)
        observations = batch.obs.swapaxes(0,1).astype(jnp.float32)
        if raw:
            features = observations
        else:
            features = network.apply(state.params,batch.carry,
                    (observations,batch.reset.T),features_only=True)
        features = jax.lax.stop_gradient(features)
        # Saved initial carry plus eight burn-in observations for older samples.
        mask = (jnp.arange(cfg['NUM_STEPS'])[:,None] >= 8) | (jnp.arange(32)[None,:] < 16)
        next_online = head.apply({'params':q},features[1:])
        if categorical:
            next_logits = head.apply({'params':target},features[1:],return_logits=True)
            selected = action_logits(next_logits,next_online.argmax(axis=-1))
            y = project_returns(jax.nn.softmax(selected,axis=-1),batch.reward.T,batch.reset[:,1:].T,cfg['GAMMA'])
        else:
            next_target = head.apply({'params':target},features[1:])
            y = targets(next_online,next_target,batch.reward.T,batch.reset[:,1:].T,cfg['GAMMA'])

        def loss_fn(params):
            metrics = {}
            if categorical:
                logits = head.apply({'params':params},features[:-1],return_logits=True)
                chosen = action_logits(logits,batch.action.T)
                log_probs = jax.nn.log_softmax(chosen,axis=-1)
                probs = jnp.exp(log_probs)
                losses = -(y * log_probs).sum(axis=-1)
                # Keep the same expected-return TD-error priority as the scalar arm.
                error = jnp.abs(((probs-y)*support()).sum(axis=-1))
                metrics['training/q_upper_mass'] = (probs[...,-1]*mask).sum()/mask.sum()
            else:
                values = head.apply({'params':params},features[:-1])
                chosen = jnp.take_along_axis(values,batch.action.T[...,None],axis=-1)[...,0]
                error = jnp.abs(chosen-y)
                losses = optax.huber_loss(chosen,y)
            loss = (losses*weights*mask).sum()/mask.sum()
            metrics['training/q_loss'] = loss
            return loss,(jnp.max(jnp.where(mask,error,0.),axis=0),metrics)
        (_, (error, metrics)),grads = jax.value_and_grad(loss_fn,has_aux=True)(q)
        updates,opt = optimizer.update(grads,opt,q)
        q = optax.apply_updates(q,updates)
        target = optax.incremental_update(q,target,.005)
        priority = priority.at[ids].set(.01+error)
        return (q,target,opt,priority),metrics

    initial = (state.params['params']['action_values'],state.target_q,state.q_optimizer,priorities)
    (q,target,opt,priorities),metrics = jax.lax.scan(gradient_step,initial,jax.random.split(key,8))
    params = copy(state.params,{'params':copy(state.params['params'],{'action_values':q})})
    return state.replace(params=params,target_q=target,q_optimizer=opt), (data,priorities,(cursor+n)%size),jax.tree.map(jnp.mean,metrics)
