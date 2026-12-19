import argparse
import os
import sys

import jax
import jax.numpy as jnp
import flax.linen as nn
import numpy as np
import optax
import time
import threading

# Compatibility for newer Optax/Flax code running on JAX versions before
# `jax.tree` was introduced.
if not hasattr(jax, "tree"):
    class _JaxTreeCompat:
        map = staticmethod(jax.tree_util.tree_map)
        leaves = staticmethod(jax.tree_util.tree_leaves)
        reduce = staticmethod(jax.tree_util.tree_reduce)

    jax.tree = _JaxTreeCompat()
if not hasattr(jax.tree, 'structure'):
    jax.tree.structure = jax.tree_util.tree_structure

from flax.training import orbax_utils
from orbax.checkpoint import (
    PyTreeCheckpointer,
    CheckpointManagerOptions,
    CheckpointManager,
)

import wandb
from flax.linen.initializers import constant, orthogonal
from typing import Sequence, NamedTuple, Dict
from flax.training.train_state import TrainState
import distrax
import functools

from wrappers import (
    LogWrapper,
    OptimisticResetVecEnvWrapper,
    BatchEnvWrapper,
    AutoResetEnvWrapper,
    ClassicDeathPenaltyWrapper,
)
from logz.batch_logging import create_log_dict, batch_log

from craftax.craftax_env import make_craftax_env_from_name
from ppo_data_parallel import active as parallel_active, shard_batch, replicate

_CHECKPOINT_WRITE_LOCK = threading.Lock()

# Code adapted from the original implementation made by Chris Lu
# Original code located at https://github.com/luchris429/purejaxrl


class ScannedRNN(nn.Module):
    spatial_gate: bool = False

    @functools.partial(
        nn.scan,
        variable_broadcast="params",
        in_axes=0,
        out_axes=0,
        split_rngs={"params": False},
    )
    @nn.compact
    def __call__(self, carry, x):
        """Applies the module."""
        rnn_state = carry
        ins, resets = x[:2]
        rnn_state = jnp.where(
            resets[:, np.newaxis],
            self.initialize_carry(ins.shape[0], ins.shape[1]),
            rnn_state,
        )
        if len(x) == 4:
            restore, saved = x[2:]
            rnn_state = jnp.where(restore[:, None], saved, rnn_state)
        if self.spatial_gate:
            from models.sru_gru import spatial_multiplier
            scale = spatial_multiplier(ins)
            # Reuse the stock Flax projections and reset convention. Only the
            # candidate preactivation gets the SRU's multiplicative transform.
            activation = lambda candidate: jnp.tanh(scale * candidate)
            return nn.GRUCell(features=ins.shape[1], activation_fn=activation)(rnn_state, ins)
        new_rnn_state, y = nn.GRUCell(features=ins.shape[1])(rnn_state, ins)
        return new_rnn_state, y

    @staticmethod
    def initialize_carry(batch_size, hidden_size):
        # Use a dummy key since the default state init fn is just zeros.
        cell = nn.GRUCell(features=hidden_size)
        return cell.initialize_carry(jax.random.PRNGKey(0), (batch_size, hidden_size))


def initialize_recurrent_carry(batch_size, config):
    if config.get('NEURAL_MAP_CHANNELS', 0):
        from models.actor_critic_neural_map import initialize_carry
        return initialize_carry(batch_size, config)
    if config.get('WORLD_VIEW') == 'oracle_regions_16':
        from symbolic_world_view import CACHE_WIDTH
        return (ScannedRNN.initialize_carry(batch_size, config['LAYER_SIZE']),
                jnp.zeros((batch_size, CACHE_WIDTH)))
    return ScannedRNN.initialize_carry(batch_size, config['LAYER_SIZE'])


def apply_mechanics_guidance(logits, observations, mode):
    if mode == 'none':
        return logits
    from models.ppo_mechanics_guidance import mechanics_proposal
    # A recommendation multiplies its action odds by exp(1.5). PPO can override it.
    return logits + 1.5 * mechanics_proposal(observations, mode)


class ActorCriticRNN(nn.Module):
    action_dim: Sequence[int]
    config: Dict

    @nn.compact
    def __call__(self, hidden, x, *, return_memory=False, features_only=False, stored_q=None, return_q=False, stored_world=None, return_world=False, return_effects=False):
        if self.config.get('NEURAL_MAP_CHANNELS', 0):
            if return_memory:
                raise ValueError('Recurrent sequence readout requires the standard GRU/SRU.')
            from models.actor_critic_neural_map import NeuralMapActorCritic
            return NeuralMapActorCritic(self.action_dim, self.config)(hidden, x)
        obs, dones = x
        reset_history = ()
        if self.config.get('SRU_PRACTICE_BANK'):
            from symbolic_motion_inputs import BASE_OBSERVATION_SIZE, MOTION_INPUT_SIZE
            local = BASE_OBSERVATION_SIZE + MOTION_INPUT_SIZE
            if obs.shape[-1] == local + self.config['LAYER_SIZE'] + 1:
                reset_history = (obs[..., -1].astype(bool), obs[..., local:-1])
                obs = obs[..., :local]
            elif obs.shape[-1] != local:
                raise ValueError('Invalid SRU practice observation width')
        world = None
        oracle = self.config.get('WORLD_VIEW') == 'oracle_regions_16'
        if oracle:
            from symbolic_world_view import LOCAL, PeriodicRegionReader
            hidden, cache = hidden
            obs, snapshot = obs[..., :LOCAL], obs[..., LOCAL:]
        elif self.config.get('WORLD_VIEW'):
            from symbolic_world_view import LOCAL, WorldReader
            world = WorldReader(self.config['LAYER_SIZE'],name='world_reader')(obs[...,LOCAL:])
            obs = obs[...,:LOCAL]
        encoder = self.config.get('SYMBOLIC_ENCODER', 'mlp')
        if encoder == 'map_mlp':
            cells=self.config.get('MAP_VIEW_SIZE',33)**2
            from symbolic_survival_map import FEATURE_SIZE
            extra=FEATURE_SIZE if self.config.get('MAP_SURVIVAL_FEATURES','none')!='none' else 0
            if obs.shape[-1]!=1345+2*cells+extra:raise ValueError('Map-GRU observation shape mismatch')
            terrain=nn.Embed(18,self.config.get('MAP_EMBEDDING_SIZE',4),name='terrain_embedding')(
                obs[...,1345:1345+cells].astype(jnp.int32))
            obs=jnp.concatenate((obs[...,:1345],terrain.reshape((*obs.shape[:-1],-1)),obs[...,1345+cells:]),axis=-1)
        if encoder in ('spatial', 'spatial_map'):
            from models.conditioned_symbolic import symbolic_spatial_features, symbolic_map_features
            # Put the partitioned environment dimension before time while the
            # per-observation CNN flattens its leading dimensions. Restore the
            # time-major layout before the GRU; parameter names/shapes match.
            env_major = parallel_active(self.config)
            feature_obs = jnp.swapaxes(obs, 0, 1) if env_major else obs
            features, shape = (symbolic_map_features(feature_obs, self.config.get('MAP_VIEW_SIZE', 33))
                               if encoder == 'spatial_map' else symbolic_spatial_features(feature_obs))
            obs = features.reshape((*shape, features.shape[-1]))
            if env_major:
                obs = jnp.swapaxes(obs, 0, 1)
        embedding = nn.Dense(
            self.config["LAYER_SIZE"],
            kernel_init=orthogonal(np.sqrt(2)),
            bias_init=constant(0.0),
        )(obs)
        if world is not None:
            embedding = embedding + world
        embedding = nn.relu(embedding)
        placement = self.config.get('SRU_RESIDUAL_PLACEMENT')
        if placement:
            from models.sru_gru import SruResidualBlock
        if placement == 'encoder':
            embedding = SruResidualBlock(expansion=4, name='encoder_residual')(embedding)
        if oracle:
            cache, residual = PeriodicRegionReader(name='world_reader')(cache, embedding, snapshot)
            embedding = embedding + residual
        observation_embedding = embedding
        paper_heads = self.config.get('SRU_RESIDUAL_ACTOR_CRITIC', False)
        if paper_heads:
            embedding = nn.relu(nn.Dense(self.config['LAYER_SIZE'], name='memory_input')(
                nn.LayerNorm(name='memory_input_norm')(embedding)))

        # Apply identically during rollout, PPO sequence replay and inference.
        # Keep the exact same GRU parameters for the no-history control.
        if self.config.get('RESET_GRU_EVERY_STEP', False):
            dones = jnp.ones_like(dones, dtype=bool)
        rnn_in = (embedding, dones, *reset_history)
        hidden, embedding = ScannedRNN(spatial_gate=self.config.get('SRU_GRU', False))(hidden, rnn_in)
        if oracle:
            hidden = (hidden, cache)
        memory_sequence = embedding
        if paper_heads:
            from models.sru_gru import ResidualDecisionHead
            features = jnp.concatenate((observation_embedding, nn.relu(embedding)), axis=-1)
            width = self.config['LAYER_SIZE']
            logits = ResidualDecisionHead(width, self.action_dim, .01, name='actor_head')(features)
            logits = apply_mechanics_guidance(logits, x[0], self.config.get('MECHANICS_GUIDANCE', 'none'))
            value = ResidualDecisionHead(width, 1, 1., name='critic_head')(features)
            outputs = hidden, distrax.Categorical(logits=logits), value[..., 0]
            return (*outputs, memory_sequence) if return_memory else outputs
        if self.config.get('GRU_CONCAT_OBSERVATION', False):
            embedding = jnp.concatenate((observation_embedding, embedding), axis=-1)

        if features_only:
            return embedding
        actor_mean = nn.Dense(
            self.config["LAYER_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        actor_mean = nn.relu(actor_mean)
        actor_mean = nn.Dense(
            self.config["LAYER_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(actor_mean)
        actor_mean = nn.relu(actor_mean)
        if placement == 'heads':
            actor_mean = SruResidualBlock(expansion=2, name='actor_residual')(actor_mean)
        actor_mean = nn.Dense(
            self.action_dim, kernel_init=orthogonal(0.01), bias_init=constant(0.0)
        )(actor_mean)

        if self.config.get('Q_REPLAY_MODE'):
            from models.replay_q import ActionValues, raw_observation
            q_input = raw_observation(x[0]) if self.config.get('Q_REPLAY_INPUT') == 'raw' else embedding
            categorical = self.config.get('Q_REPLAY_DISTRIBUTION') == 'c51'
            q = (ActionValues(self.action_dim,categorical=categorical,name='action_values')(jax.lax.stop_gradient(q_input))
                 if stored_q is None else stored_q)
            beta = self.param('q_beta',nn.initializers.zeros,())
            raw_logits = actor_mean
            if self.config['Q_REPLAY_MODE'] == 'guided':
                actor_mean = actor_mean + beta * jax.lax.stop_gradient(q)
        if self.config.get('LOOPED_WORLD_MODEL'):
            from models.looped_symbolic_world import SymbolicWorld
            if stored_world is None:
                action_ids = jnp.broadcast_to(jnp.arange(self.action_dim), actor_mean.shape)
                world_features = SymbolicWorld(name='symbolic_world')(x[0], action_ids)
            else:
                world_features = stored_world
            bias = nn.Dense(1, use_bias=False, kernel_init=nn.initializers.zeros,
                            name='world_readout')(jax.lax.stop_gradient(world_features))[...,0]
            base_logits = actor_mean
            actor_mean = actor_mean + bias
        if self.config.get('SRU_ACTOR_SKIP'):
            actor_mean = actor_mean + nn.Dense(
                self.action_dim, use_bias=False, kernel_init=nn.initializers.zeros,
                name='actor_skip')(embedding)
        effect_logits = None
        effect_mode = self.config.get('ACTION_EFFECT_MODE', 'control')
        if effect_mode != 'control':
            from models.scratch_action_effects import ActionEffectHead
            policy_delta, effect_logits = ActionEffectHead(
                mode=effect_mode, num_actions=self.action_dim,
                literal_init=self.config.get('EFFECT_RULE_INIT', 'random'), name='action_effects'
            )(memory_sequence, return_effects=return_effects)
            if not (self.config.get('MASK_ACTION_EFFECTS', False) or self.config.get('EFFECT_AUX_ONLY', False)):
                actor_mean = actor_mean + policy_delta
        actor_mean = apply_mechanics_guidance(actor_mean, x[0], self.config.get('MECHANICS_GUIDANCE', 'none'))
        pi = distrax.Categorical(logits=actor_mean)

        critic = nn.Dense(
            self.config["LAYER_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(embedding)
        critic = nn.relu(critic)
        critic = nn.Dense(
            self.config["LAYER_SIZE"],
            kernel_init=orthogonal(2),
            bias_init=constant(0.0),
        )(critic)
        critic = nn.relu(critic)
        if placement == 'heads':
            critic = SruResidualBlock(expansion=2, name='critic_residual')(critic)
        critic = nn.Dense(1, kernel_init=orthogonal(1.0), bias_init=constant(0.0))(
            critic
        )

        outputs = (hidden, pi, jnp.squeeze(critic, axis=-1))
        if return_world:
            return (*outputs, world_features, base_logits)
        if return_q:
            return (*outputs, q, raw_logits)
        if return_effects:
            return (*outputs, effect_logits)
        return (*outputs, memory_sequence) if return_memory else outputs


class Transition(NamedTuple):
    done: jnp.ndarray
    action: jnp.ndarray
    value: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    obs: jnp.ndarray
    info: jnp.ndarray


def recurrent_ppo_loss(params, network, init_hstate, traj_batch, gae, targets, config, decoder=None):
    """PPO loss over a GLOBAL recurrent minibatch, including normalization."""
    use_effects = config.get('ACTION_EFFECT_MODE', 'control') != 'control'
    readout = {}
    if use_effects:
        readout['return_effects'] = True
    elif decoder is not None:
        readout['return_memory'] = True
    outputs = network.apply(params, init_hstate, (traj_batch.obs, traj_batch.done),
                            **readout,
                            **({"stored_world":traj_batch.info["world_features"]} if config.get("LOOPED_WORLD_MODEL") else {}),
                            **({"stored_q":traj_batch.info["action_q"]} if config.get("Q_REPLAY_MODE") else {}))
    _, pi, value = outputs[:3]
    if config.get("SEARCH_LEAF_WEIGHT") is not None:
        from models.one_step_search import with_search_bias
        pi = with_search_bias(pi, traj_batch.info["search_bias"])
    if config.get("VERIFIED_PLANNER") or config.get("BRANCH_SEARCH"):
        pi = distrax.Categorical(logits=pi.logits + traj_batch.info["planner_bonus"])
    log_prob = pi.log_prob(traj_batch.action)
    value_pred_clipped = traj_batch.value + (value-traj_batch.value).clip(
        -config['CLIP_EPS'], config['CLIP_EPS'])
    value_losses = jnp.square(value-targets)
    value_losses_clipped = jnp.square(value_pred_clipped-targets)
    value_loss = .5*jnp.maximum(value_losses, value_losses_clipped).mean()
    ratio = jnp.exp(log_prob-traj_batch.log_prob)
    gae = (gae-gae.mean())/(gae.std()+1e-8)
    loss_actor1 = ratio*gae
    loss_actor2 = jnp.clip(ratio, 1.-config['CLIP_EPS'], 1.+config['CLIP_EPS'])*gae
    loss_actor = -jnp.minimum(loss_actor1, loss_actor2)
    loss_actor = loss_actor.mean()
    entropy = pi.entropy().mean()
    total_loss = loss_actor+config['VF_COEF']*value_loss-config['ENT_COEF']*entropy
    if config.get('SRU_GRU') and config.get('SRU_IDENTITY_COEF', 0.):
        from models.sru_gru import gate_penalty
        total_loss += config['SRU_IDENTITY_COEF'] * gate_penalty(params)
    metrics = (value_loss, loss_actor, entropy)
    if use_effects:
        from models.scratch_action_effects import effect_loss
        loss = effect_loss(outputs[3], traj_batch.action, traj_batch.info['effect_targets'],
                           ~traj_batch.info['returned_episode'])
        total_loss += config.get('EFFECT_LOSS_COEF', 0.1) * loss
        metrics += (loss,)
    if decoder is not None:
        from models.sru_map_reconstruction import STRIDE, reconstruction_loss
        loss, recall = reconstruction_loss(decoder, outputs[3][::STRIDE], traj_batch.info['map_queries'][::STRIDE])
        total_loss += config['SRU_MAP_COEF'] * loss
        metrics += (loss, *recall)
    return total_loss, metrics


def make_train(config):
    effect_mode = config.get('ACTION_EFFECT_MODE', 'control')
    use_effects = effect_mode != 'control'
    if effect_mode not in ('control', 'neural', 'rules'):
        raise ValueError(f'Unknown action effect mode {effect_mode!r}')
    if config.get('EFFECT_AUX_ONLY', False) and effect_mode != 'neural':
        raise ValueError('Auxiliary-only action effects require the neural effect head.')
    rule_init = config.get('EFFECT_RULE_INIT', 'random')
    if rule_init not in ('random', 'one_literal') or (rule_init != 'random' and effect_mode != 'rules'):
        raise ValueError('The one_literal initialization is available only for the rules action-effect head.')
    if use_effects:
        from models.scratch_action_effects import effect_targets
        if (config['ENV_NAME'] != 'Craftax-Classic-Symbolic-v1' or config.get('MEMORY_TYPE', 'gru') != 'gru'
                or config.get('SYMBOLIC_ENCODER', 'mlp') != 'mlp' or not config.get('MOTION_INPUTS')
                or config.get('SRU_GRU') or config.get('NEURAL_MAP_CHANNELS') or config.get('WORLD_VIEW')):
            raise ValueError('Action effects require the motion-input Classic symbolic GRU.')
        coefficient = config.get('EFFECT_LOSS_COEF', 0.1)
        if not np.isfinite(coefficient) or coefficient < 0:
            raise ValueError('effect_loss_coef must be a finite nonnegative number')
    if config.get('DATA_PARALLEL_DEVICES', 1) > 1 and not parallel_active(config):
        raise ValueError('Use ppo_data_parallel.compile_train/execute_train for multi-device PPO')
    config.setdefault('START_TIMESTEPS',0)
    config["TOTAL_UPDATES"] = (
        config["TOTAL_TIMESTEPS"] // config["NUM_STEPS"] // config["NUM_ENVS"]
    )
    lr_horizon=config.get('LR_HORIZON_TIMESTEPS') or config['TOTAL_TIMESTEPS']
    if lr_horizon<config['TOTAL_TIMESTEPS']:raise ValueError('LR horizon must cover the training target')
    config['LR_HORIZON_UPDATES']=lr_horizon//config['NUM_STEPS']//config['NUM_ENVS']
    config['NUM_UPDATES']=(config['TOTAL_TIMESTEPS']-config['START_TIMESTEPS'])//config['NUM_STEPS']//config['NUM_ENVS']
    config["MINIBATCH_SIZE"] = (
        config["NUM_ENVS"] * config["NUM_STEPS"] // config["NUM_MINIBATCHES"]
    )

    # Create environment
    env = make_craftax_env_from_name(
        config["ENV_NAME"], False if config.get('ALL22_TERMINAL_BONUS') is not None or config.get('MOTION_INPUTS',False) or config.get('SYMBOLIC_ENCODER') in ('spatial_map','map_mlp') or config.get("DEATH_PENALTY", 0.) or config.get('LAVA_PENALTY',0.) or config.get('DIAMOND_REWARD', 1.) != 1. or config.get('PLANT_REWARD', 1.) != 1. else not config["USE_OPTIMISTIC_RESETS"]
    )
    env_params = env.default_params

    if config.get("DEATH_PENALTY", 0.):
        env = ClassicDeathPenaltyWrapper(env, config["DEATH_PENALTY"])
    if config.get('LAVA_PENALTY',0.):
        from wrappers import ClassicLavaPenaltyWrapper
        env=ClassicLavaPenaltyWrapper(env,config['LAVA_PENALTY'])
    if config.get('DIAMOND_REWARD', 1.) != 1. or config.get('PLANT_REWARD', 1.) != 1.:
        from wrappers import ClassicAchievementRewardWrapper
        env = ClassicAchievementRewardWrapper(env, config.get('DIAMOND_REWARD', 1.), config.get('PLANT_REWARD', 1.))

    if config.get('ALL22_TERMINAL_BONUS') is not None:
        from wrappers import ClassicCompletionWrapper
        if config["ENV_NAME"] != "Craftax-Classic-Symbolic-v1":
            raise ValueError("Completion bonus requires Craftax Classic Symbolic")
        env = ClassicCompletionWrapper(env, config['ALL22_TERMINAL_BONUS'])

    from symbolic_map_memory import with_map_memory
    env = with_map_memory(env, config)
    from symbolic_motion_inputs import with_motion_inputs
    env = with_motion_inputs(env, config)
    use_map = config.get('SRU_MAP_COEF', 0.) > 0
    if use_map:
        from models.sru_map_reconstruction import TargetWrapper, MapTrainState, init_decoder, sample_queries, STRIDE, QUERY_COUNT
        if not config.get('SRU_GRU') or config.get('USE_OPTIMISTIC_RESETS') or config.get('CTEC_COEF'):
            raise ValueError('SRU map reconstruction requires the standard-reset SRU')
        env = TargetWrapper(env)

    # Wrap with some extra logging
    env = LogWrapper(env)
    use_replay = config.get('SRU_FAILURE_REPLAY', False)
    if use_replay and (not config.get('SRU_GRU') or use_map
            or config['USE_OPTIMISTIC_RESETS'] or config['ENV_NAME'] != 'Craftax-Classic-Symbolic-v1'):
        raise ValueError('Failure seed replay requires the regular, standard-reset Classic SRU')

    # Wrap with a batcher, maybe using optimistic resets
    if config["USE_OPTIMISTIC_RESETS"]:
        env = OptimisticResetVecEnvWrapper(
            env,
            num_envs=config["NUM_ENVS"],
            reset_ratio=min(config["OPTIMISTIC_RESET_RATIO"], config["NUM_ENVS"]),
        )
    else:
        if use_replay:
            from failure_seed_replay import FailureSeedAutoReset
            env = FailureSeedAutoReset(env)
        else:
            env = AutoResetEnvWrapper(env)
        env = BatchEnvWrapper(env, num_envs=config["NUM_ENVS"])

    def linear_schedule(count):
        frac = (
            1.0
            - (count // (config["NUM_MINIBATCHES"] * config["UPDATE_EPOCHS"]))
            / config["LR_HORIZON_UPDATES"]
        )
        return config["LR"] * frac

    use_sru = config.get('SRU_GRU', False)
    use_sru_schedule = config.get('SRU_LR_ANNEAL_FROM') is not None or config.get('SRU_LR_ANNEAL_UNTIL') is not None
    if use_sru_schedule:
        from models.sru_gru import apply_scaled_updates, learning_rate_scale
        start,end = config.get('SRU_LR_ANNEAL_FROM'),config.get('SRU_LR_ANNEAL_UNTIL')
        batch = config['NUM_STEPS'] * config['NUM_ENVS']
        if (not use_sru or config['ANNEAL_LR'] or type(start) is not int or type(end) is not int
                or not 0 <= start < end or start % batch or end % batch
                or not 0 < config['SRU_LR_FINAL_FRACTION'] <= 1):
            raise ValueError('SRU learning-rate schedule requires aligned start/end steps, a positive floor, and fixed base rates')

    initial_alpha = config.get("NETWORK_IDBD_INITIAL_ALPHA")
    idbd_rate = config.get("NETWORK_IDBD_META_RATE")
    if idbd_rate is not None:
        from network_idbd import network_idbd, curvature_probe, diagnostics, sutton_idbd, sutton_diagnostics

    def optimizer():
        lr = linear_schedule if config['ANNEAL_LR'] else config['LR']
        if initial_alpha is not None:
            return sutton_idbd(initial_alpha, idbd_rate, config["MAX_GRAD_NORM"])
        if idbd_rate is not None:
            return network_idbd(lr, idbd_rate, config["MAX_GRAD_NORM"])
        if use_sru:
            from models.sru_gru import make_optimizer
            if config.get('SRU_RESIDUAL_ACTOR_CRITIC') and config['ANNEAL_LR']:
                gate_lr = lambda count: linear_schedule(count) * (config['SRU_GATE_LR'] / config['LR'])
                return make_optimizer(config, lr, gate_lr=gate_lr)
            return make_optimizer(config, lr)
        return optax.chain(optax.clip_by_global_norm(config['MAX_GRAD_NORM']),
                           optax.adam(lr, eps=1e-5))

    use_ctec=config.get('CTEC_COEF',0.)>0
    use_q = bool(config.get('Q_REPLAY_MODE'))
    use_world = bool(config.get('LOOPED_WORLD_MODEL'))
    if use_world:
        from models import looped_symbolic_world
        state_class = looped_symbolic_world.WorldTrainState
    elif use_q:
        from models import replay_q
        state_class = replay_q.QTrainState
    elif use_ctec:
        from ctec import ExplorationTrainState, initialize, update_curiosity
        state_class=ExplorationTrainState
    elif use_replay:
        from failure_seed_replay import ReplayTrainState, SLOTS
        state_class = ReplayTrainState
    else:state_class=MapTrainState if use_map else TrainState

    def extra_state(key, params):
        if use_world:
            return dict(world_opt=looped_symbolic_world.optimizer.init(params['params']['symbolic_world']))
        if use_q:
            q = params['params']['action_values']
            return dict(target_q=q,q_optimizer=replay_q.optimizer.init(q))
        if use_replay:
            shape = (config['NUM_ENVS'], SLOTS)
            return dict(replay_keys=jnp.zeros((*shape, 2), jnp.uint32), replay_failures=jnp.zeros(shape, jnp.int32))
        if use_map:
            return {'decoder': init_decoder(config['LAYER_SIZE'], jax.random.fold_in(key, 149))}
        return {'curiosity': initialize(config, key)} if use_ctec else {}
    initial_local_params=None
    if config.get('LOCAL_POLICY_INIT') and not config.get('RESUME_FROM'):
        from symbolic_world_view import source_params
        initial_local_params=source_params(config['LOCAL_POLICY_INIT'])
    restored_train_state=None
    if config.get('RESUME_FROM'):
        if config.get('MEMORY_TYPE','gru')!='gru':raise ValueError('Recurrent resume currently supports GRU')
        restore_net=ActorCriticRNN(env.action_space(env_params).n,config=config)
        restore_params=restore_net.init(jax.random.PRNGKey(0),
            initialize_recurrent_carry(1,config),
            (jnp.zeros((1,1,*env.observation_space(env_params).shape)),jnp.zeros((1,1),bool)))
        template=state_class.create(apply_fn=restore_net.apply,params=restore_params,tx=optimizer(),
            **extra_state(jax.random.PRNGKey(0),restore_params))
        checkpoint_path=os.path.join(config['RESUME_FROM'],str(config['RESUME_STEP']))
        if os.path.isdir(os.path.join(checkpoint_path,'default')):
            checkpoint_path=os.path.join(checkpoint_path,'default')
        # Legacy CheckpointManager.restore silently returns None for a direct
        # PyTree payload, which would otherwise fall back to fresh weights.
        checkpointer = PyTreeCheckpointer()
        if use_sru:
            from models.sru_gru import has_spatial_gate, transplant_gru
            payload = checkpointer.restore(checkpoint_path)
            source = payload['params']
            additions = set(restore_params['params']) - set(source['params'])
            residual_groups = {'heads': {'actor_residual', 'critic_residual'},
                               'encoder': {'encoder_residual'}}.get(config.get('SRU_RESIDUAL_PLACEMENT'))
            if (additions == {'world_reader'} and config.get('WORLD_VIEW') == 'oracle_regions_16'
                    or additions == {'actor_skip'} and config.get('SRU_ACTOR_SKIP')
                    or additions == residual_groups):
                from symbolic_world_view import transplant
                from flax import serialization
                expanded = transplant(restore_params, source, new_module=additions)
                # Preserve all existing Adam moments; new parameter leaves start at zero.
                destination = serialization.to_state_dict(template)
                def overlay(new, old):
                    if isinstance(new, dict) and isinstance(old, dict):
                        return {key: overlay(value, old[key]) if key in old else value
                                for key, value in new.items()}
                    return old
                original = TrainState.create(apply_fn=restore_net.apply, params=source, tx=optimizer())
                original = checkpointer.restore(checkpoint_path, item=original)
                destination = overlay(destination, serialization.to_state_dict(original))
                restored_train_state = serialization.from_state_dict(template, destination).replace(params=expanded)
            elif not has_spatial_gate(source):
                restored_train_state = template.replace(params=transplant_gru(restore_params, source))
                print(f'Transferred pretrained GRU weights at {config["START_TIMESTEPS"]:,}; '
                      'initialized the SRU gate to identity and restarted Adam.', flush=True)
            elif (use_map and 'decoder' not in payload) or (use_replay and 'replay_keys' not in payload):
                base = TrainState.create(apply_fn=restore_net.apply, params=restore_params, tx=optimizer())
                base = checkpointer.restore(checkpoint_path, item=base)
                restored_train_state = template.replace(params=base.params, opt_state=base.opt_state, step=base.step)
            else:
                restored_train_state = checkpointer.restore(checkpoint_path, item=template)
        else:
            restored_train_state = checkpointer.restore(checkpoint_path, item=template)
        if restored_train_state is None:raise ValueError('Checkpoint did not contain a recurrent train state')
        print(f'Loaded recurrent weights at {config["START_TIMESTEPS"]:,}; environment and hidden state reset.',flush=True)

    def train(rng, online_input=None):
        # INIT NETWORK
        if config.get('MEMORY_TYPE','gru') == 'transformer':
            from models.actor_critic_transformer import ActorCriticTransformer
            network = ActorCriticTransformer(env.action_space(env_params).n,config=config)
            initialize_memory = lambda: ActorCriticTransformer.initialize_carry(
                config['NUM_ENVS'],config.get('TRANSFORMER_CONTEXT',64),env.observation_space(env_params).shape[0])
        else:
            network = ActorCriticRNN(env.action_space(env_params).n, config=config)
            initialize_memory = lambda: initialize_recurrent_carry(config['NUM_ENVS'],config)
        rng, _rng = jax.random.split(rng)
        init_x = (
            jnp.zeros(
                (1, config["NUM_ENVS"], *env.observation_space(env_params).shape)
            ),
            jnp.zeros((1, config["NUM_ENVS"])),
        )
        init_hstate = initialize_memory()
        network_params = network.init(_rng, init_hstate, init_x)
        if initial_local_params is not None:
            from symbolic_world_view import transplant
            network_params=transplant(network_params,initial_local_params)
        train_state = state_class.create(
            apply_fn=network.apply,
            params=network_params,
            tx=optimizer(),
            **extra_state(jax.random.fold_in(rng,8123),network_params),
        )
        if restored_train_state is not None:train_state=restored_train_state
        train_state = replicate(train_state, config)

        # INIT ENV
        rng, _rng = jax.random.split(rng)
        obsv, env_state = env.reset(_rng, env_params)
        if use_replay:
            env_state = env_state.replace(keys=train_state.replay_keys, failures=train_state.replay_failures)
        init_hstate = initialize_memory()
        obsv, env_state, init_hstate = shard_batch((obsv, env_state, init_hstate), 0, config)

        # TRAIN LOOP
        def _update_step(runner_state, unused):
            if use_q:
                runner_state, q_ring, _ = runner_state
            # COLLECT TRAJECTORIES
            def _env_step(runner_state, rollout_index):
                (
                    train_state,
                    env_state,
                    last_obs,
                    last_done,
                    hstate,
                    rng,
                    update_step,
                ) = runner_state
                rng, _rng = jax.random.split(rng)
                if use_map:
                    # Label the pre-action observation, before an autoreset can replace its world.
                    def label(_):
                        keys = jax.random.split(jax.random.fold_in(_rng, 7291), config['NUM_ENVS'])
                        return jax.vmap(sample_queries)(env_state.env_state, keys)
                    map_queries = jax.lax.cond(rollout_index % STRIDE == 0, label,
                        lambda _: jnp.zeros((config['NUM_ENVS'], QUERY_COUNT, 5), jnp.int16), None)

                # SELECT ACTION
                ac_in = (last_obs[np.newaxis, :], last_done[np.newaxis, :])
                if use_world:
                    hstate, pi, value, world_features, base_logits = network.apply(
                        train_state.params,hstate,ac_in,return_world=True)
                elif use_q:
                    hstate, pi, value, action_q, raw_logits = network.apply(train_state.params,hstate,ac_in,return_q=True)
                else:
                    hstate, pi, value = network.apply(train_state.params, hstate, ac_in)
                if use_search:
                    steps = config['START_TIMESTEPS'] + update_step * config['NUM_STEPS'] * config['NUM_ENVS']
                    weight = leaf_weight(config, steps)
                    keys = jax.random.split(jax.random.fold_in(_rng, 30719), config['NUM_ENVS'])
                    bias = search_bias(search_env, network, train_state.params, hstate, env_state.env_state,
                                       keys, config, weight)
                    proposal = pi.sample(seed=_rng)
                    pi = with_search_bias(pi, bias[None])
                if use_planner:
                    keys = jax.random.split(jax.random.fold_in(_rng, 3319), config['NUM_ENVS'])
                    if branch_search:
                        root = env_state.env_state
                        if online_branch:
                            branches = decode(branch_net.apply(unused, root.history), root.history)
                        else:
                            branches = predict_branches(root, keys)
                        real_steps = update_step * (config['NUM_ENVS'] * config['NUM_STEPS']) + config['START_TIMESTEPS']
                        weight = jnp.clip((real_steps - 2_000_000) / 8_000_000, 0., 1.)
                        bonus = search_bonus(network, train_state.params, hstate, branches, config['GAMMA'], weight)
                        if config.get('BRANCH_EXAMPLES'):
                            record_examples(config['BRANCH_EXAMPLES'], update_step, rollout_index, root.history, branches)
                    else:
                        bonus = planner_bonus(env_state.env_state, pi.logits[0], keys)
                    bonus = shard_batch(bonus, 0, config)
                    pi = distrax.Categorical(logits=pi.logits + bonus)
                action = pi.sample(seed=_rng)
                log_prob = pi.log_prob(action)
                value, action, log_prob = (
                    value.squeeze(0),
                    action.squeeze(0),
                    log_prob.squeeze(0),
                )

                # STEP ENV
                rng, _rng = jax.random.split(rng)
                obsv, env_state, reward, done, info = env.step(
                    _rng, env_state, action, env_params
                )
                obsv, env_state, reward, done, info = shard_batch(
                    (obsv, env_state, reward, done, info), 0, config)
                if use_map:
                    info = dict(info, map_queries=shard_batch(map_queries, 0, config))
                if use_search:
                    info = dict(info, search_bias=bias, search_changed=(action != proposal[0]))
                if use_q:
                    info = dict(info,action_q=action_q[0],q_changed=pi.mode()[0] != raw_logits[0].argmax(-1))
                if use_world:
                    info = dict(info, world_features=world_features[0],
                                world_changed=pi.mode()[0] != base_logits[0].argmax(-1))
                if use_planner:
                    info = dict(info, planner_bonus=bonus)
                if use_effects:
                    # Only same-episode transitions contribute to the auxiliary loss.
                    # The done flag here belongs to the action just taken, unlike last_done.
                    info = dict(info, effect_targets=effect_targets(last_obs, obsv, action, done))
                transition = Transition(
                    last_done, action, value, reward, log_prob, last_obs, info
                )
                runner_state = (
                    train_state,
                    env_state,
                    obsv,
                    done,
                    hstate,
                    rng,
                    update_step,
                )
                return runner_state, transition

            initial_hstate = runner_state[-3]
            runner_state, traj_batch = jax.lax.scan(
                _env_step, runner_state, jnp.arange(config["NUM_STEPS"]) if use_map or config.get("BRANCH_EXAMPLES") else None, config["NUM_STEPS"]
            )

            if online_branch:
                info = dict(traj_batch.info)
                factual = info.pop('world_transition')
                factual.update(action=traj_batch.action, reward=traj_batch.reward,
                               done=info['returned_episode'])
                traj_batch = traj_batch._replace(info=info)

            # CALCULATE ADVANTAGE
            (
                train_state,
                env_state,
                last_obs,
                last_done,
                hstate,
                rng,
                update_step,
            ) = runner_state
            ac_in = (last_obs[np.newaxis, :], last_done[np.newaxis, :])
            _, _, last_val = network.apply(train_state.params, hstate, ac_in)
            last_val = last_val.squeeze(0)

            curiosity_metrics={}
            if use_planner:
                _, original_pi, _ = network.apply(train_state.params, initial_hstate, (traj_batch.obs, traj_batch.done))
                bonuses = traj_batch.info['planner_bonus']
                replay_pi = distrax.Categorical(logits=original_pi.logits + bonuses)
                log_ratio = replay_pi.log_prob(traj_batch.action) - traj_batch.log_prob
                curiosity_metrics['training/planner_ratio_error'] = jnp.abs(jnp.expm1(log_ratio)).max()
                curiosity_metrics['training/planner_active_fraction'] = bonuses.any(axis=-1).mean()
            if use_ctec:
                curiosity,bonus,curiosity_metrics=update_curiosity(train_state.curiosity,
                    traj_batch.obs,traj_batch.action,traj_batch.done,traj_batch.reward,
                    jax.random.fold_in(rng,9917),update_step,config)
                train_state=train_state.replace(curiosity=curiosity)
                traj_batch=traj_batch._replace(reward=traj_batch.reward+bonus)

            def _calculate_gae(traj_batch, last_val, last_done):
                def _get_advantages(carry, transition):
                    gae, next_value, next_done = carry
                    done, value, reward = (
                        transition.done,
                        transition.value,
                        transition.reward,
                    )
                    delta = (
                        reward + config["GAMMA"] * next_value * (1 - next_done) - value
                    )
                    gae = (
                        delta
                        + config["GAMMA"] * config["GAE_LAMBDA"] * (1 - next_done) * gae
                    )
                    return (gae, value, done), gae

                _, advantages = jax.lax.scan(
                    _get_advantages,
                    (jnp.zeros_like(last_val), last_val, last_done),
                    traj_batch,
                    reverse=True,
                    unroll=16,
                )
                return advantages, advantages + traj_batch.value

            advantages, targets = _calculate_gae(traj_batch, last_val, last_done)
            if use_sru_schedule:
                lr_scale = learning_rate_scale(config, update_step)

            # UPDATE NETWORK
            def _update_epoch(update_state, unused):
                def _update_minbatch(train_state, batch_info):
                    batch_info = shard_batch(batch_info, 1, config)
                    init_hstate, traj_batch, advantages, targets = batch_info

                    def _loss_fn(params, decoder=None):
                        return recurrent_ppo_loss(params, network,
                            jax.tree_util.tree_map(lambda a:a[0],init_hstate),
                            traj_batch, advantages, targets, config, decoder)

                    if use_map:
                        grad_fn = jax.value_and_grad(_loss_fn, argnums=(0, 1), has_aux=True)
                        total_loss, (grads, decoder_grads) = grad_fn(train_state.params, train_state.decoder.params)
                        decoder = train_state.decoder.apply_gradients(grads=replicate(decoder_grads, config))
                        train_state = train_state.replace(decoder=decoder)
                    else:
                        total_loss, grads = jax.value_and_grad(_loss_fn, has_aux=True)(train_state.params)
                    if use_sru:
                        from models.sru_gru import mask_warmup_gradients
                        grads = mask_warmup_gradients(grads, train_state.step, config)
                    # This constraint makes the complete global gradient
                    # available before Optax's global-norm clip and Adam.
                    grads = replicate(grads, config)
                    if idbd_rate is not None:
                        probe_key = jax.random.fold_in(jax.random.PRNGKey(config["SEED"] ^ 0x49444244), train_state.step)
                        curvature = curvature_probe(network, train_state.params, jax.tree_util.tree_map(lambda a: a[0], init_hstate),
                                                    traj_batch.obs, traj_batch.done, probe_key, config["VF_COEF"])
                        changes, state = train_state.tx.update(grads, train_state.opt_state, train_state.params, curvature=curvature)
                        train_state = train_state.replace(step=train_state.step+1, params=optax.apply_updates(train_state.params, changes), opt_state=state)
                    elif use_sru_schedule:
                        train_state = apply_scaled_updates(train_state, grads, lr_scale)
                    else:
                        train_state = train_state.apply_gradients(grads=grads)
                    train_state = replicate(train_state, config)
                    return train_state, total_loss

                (
                    train_state,
                    init_hstate,
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                ) = update_state

                rng, _rng = jax.random.split(rng)
                permutation = jax.random.permutation(_rng, config["NUM_ENVS"])
                batch = (init_hstate, traj_batch, advantages, targets)

                shuffled_batch = jax.tree.map(
                    lambda x: jnp.take(x, permutation, axis=1), batch
                )

                minibatches = jax.tree.map(
                    lambda x: jnp.swapaxes(
                        jnp.reshape(
                            x,
                            [x.shape[0], config["NUM_MINIBATCHES"], -1]
                            + list(x.shape[2:]),
                        ),
                        1,
                        0,
                    ),
                    shuffled_batch,
                )

                train_state, total_loss = jax.lax.scan(
                    _update_minbatch, train_state, minibatches
                )
                update_state = (
                    train_state,
                    init_hstate,
                    traj_batch,
                    advantages,
                    targets,
                    rng,
                )
                return update_state, total_loss

            init_hstate = jax.tree_util.tree_map(lambda a:a[None,...],initial_hstate)
            update_state = (
                train_state,
                init_hstate,
                traj_batch,
                advantages,
                targets,
                rng,
            )
            update_state, loss_info = jax.lax.scan(
                _update_epoch, update_state, None, config["UPDATE_EPOCHS"]
            )
            train_state = update_state[0]
            if use_replay:
                train_state = train_state.replace(replay_keys=env_state.keys, replay_failures=env_state.failures)
            metric = jax.tree.map(
                lambda x: (x * traj_batch.info["returned_episode"]).sum()
                / traj_batch.info["returned_episode"].sum(),
                {k:v for k,v in traj_batch.info.items() if k not in ("map_queries","search_bias","search_changed","action_q","q_changed","world_features","world_changed","effect_targets","planner_bonus")},
            )
            if use_effects:
                metric['training/action_effect_loss'] = loss_info[1][3].mean()
            if use_q:
                train_state, q_ring, q_metrics = replay_q.update(train_state,q_ring,network,config,
                    traj_batch,last_obs,last_done,initial_hstate,jax.random.fold_in(rng,1711))
                abs_q = jnp.abs(traj_batch.info['action_q'])
                metric['training/q_abs_mean'] = abs_q.mean()
                metric['training/q_abs_max'] = abs_q.max()
                metric.update(q_metrics)
                if config.get('Q_REPLAY_DISTRIBUTION') == 'c51':
                    best_two, _ = jax.lax.top_k(traj_batch.info['action_q'], 2)
                    metric['training/q_top_gap'] = (best_two[...,0] - best_two[...,1]).mean()
                metric.update({'training/q_beta':train_state.params['params']['q_beta'],
                               'training/q_changed_fraction':traj_batch.info['q_changed'].mean()})
            if use_search:
                metric['training/search_changed_fraction'] = traj_batch.info['search_changed'].mean()
                metric['training/search_bias_rms'] = jnp.sqrt(jnp.square(traj_batch.info['search_bias']).mean())
            if use_replay:
                ended = traj_batch.info['returned_episode']
                replayed = traj_batch.info['curriculum/replayed_episode'].astype(bool)
                for label, selected in (('replay', replayed), ('fresh', ~replayed)):
                    count = (ended & selected).sum()
                    event = 'replayed_all22' if label == 'replay' else 'fresh_all22'
                    hits = (traj_batch.info['curriculum/'+event] * ended).sum()
                    metric['curriculum/'+label+'_completed_count'] = count
                    metric['curriculum/'+label+'_all22_count'] = hits
            if use_map:
                map_loss, accuracy, long_hits, long_count = loss_info[1][3:]
                metric['training/map_reconstruction_loss'] = map_loss.mean()
                metric['training/map_recall_accuracy'] = accuracy.mean()
                metric['training/map_recall_age100_accuracy'] = long_hits.sum() / jnp.maximum(long_count.sum(), 1)
                metric['training/map_recall_age100_queries'] = long_count.sum() / config['UPDATE_EPOCHS']
            if initial_alpha is not None:
                metric.update(sutton_diagnostics(train_state.opt_state, initial_alpha))
            elif idbd_rate is not None:
                metric.update(diagnostics(train_state.opt_state))
            if use_world:
                train_state, world_metrics = looped_symbolic_world.update(train_state,traj_batch,last_obs,
                    last_done,jax.random.fold_in(rng,19407))
                metric.update(world_metrics)
                metric['training/wm_changed_fraction'] = traj_batch.info['world_changed'].mean()
            if config.get('SRU_PRACTICE_BANK'):
                for key in ('practice/all_starts','practice/bank_starts','practice/near_starts'):
                    metric[key] = traj_batch.info[key].sum()
            metric.update(curiosity_metrics)
            if use_sru:
                from models.sru_gru import gate_penalty, warmup_minibatches
                metric['training/sru_identity_penalty'] = gate_penalty(train_state.params)
                metric['training/sru_pretrained_frozen'] = (train_state.step <= warmup_minibatches(config)).astype(jnp.float32)
            if use_sru_schedule:
                metric['training/sru_gate_learning_rate'] = config['SRU_GATE_LR'] * lr_scale
                metric['training/sru_pretrained_learning_rate'] = config['LR'] * lr_scale
            elif config.get('SRU_RESIDUAL_ACTOR_CRITIC') and config['ANNEAL_LR']:
                count = train_state.step - config['NUM_MINIBATCHES'] * config['UPDATE_EPOCHS']
                metric['training/learning_rate'] = linear_schedule(count)
                metric['training/sru_gate_learning_rate'] = linear_schedule(count) * (config['SRU_GATE_LR'] / config['LR'])
            rng = update_state[-1]
            if config["DEBUG"] and config["USE_WANDB"]:

                def callback(metric, update_step):
                    to_log = create_log_dict(metric, config)
                    batch_log(update_step, to_log, config)

                jax.debug.callback(callback, metric, update_step)

            if config["SAVE_POLICY"] and config["USE_WANDB"] and config.get("SAVE_POLICY_MILESTONES"):
                batch_size = config["NUM_ENVS"] * config["NUM_STEPS"]
                milestone_updates = jnp.asarray(tuple(
                    (step-config['START_TIMESTEPS']+batch_size-1)//batch_size for step in config["SAVE_POLICY_MILESTONES"]), jnp.int32)
                current_update = update_step+1

                def save_checkpoint(ts, completed_update):
                    # Python integer arithmetic keeps 10B labels safe with JAX int32.
                    step = config['START_TIMESTEPS']+int(np.asarray(completed_update))*batch_size
                    with _CHECKPOINT_WRITE_LOCK:
                        if parallel_active(config):
                            from ppo_data_parallel import save_checkpoint_from_callback
                            save_checkpoint_from_callback(os.path.join(wandb.run.dir, 'policies'),
                                step, ts, config['POLICY_MAX_TO_KEEP'])
                        else:
                            manager = CheckpointManager(os.path.join(wandb.run.dir, 'policies'),
                                PyTreeCheckpointer(), CheckpointManagerOptions(
                                    max_to_keep=config["POLICY_MAX_TO_KEEP"], create=True))
                            manager.save(step, ts, save_kwargs={"save_args": orbax_utils.save_args_from_target(ts)})
                            manager.wait_until_finished()
                    print(f'Saved RNN checkpoint at {step:,} steps', flush=True)

                def save_branch(unused):
                    jax.debug.callback(save_checkpoint, train_state, current_update,
                                       ordered=not parallel_active(config))
                    return jnp.asarray(0)

                jax.lax.cond(jnp.any(current_update == milestone_updates), save_branch,
                             lambda _: jnp.asarray(0), operand=None)

            runner_state = (
                train_state,
                env_state,
                last_obs,
                last_done,
                hstate,
                rng,
                update_step + 1,
            )
            if use_q:
                runner_state = (runner_state,q_ring,update_step+1)
            if online_branch:
                return runner_state, metric, factual
            return runner_state, metric

        rng, _rng = jax.random.split(rng)
        runner_state = (
            train_state,
            env_state,
            obsv,
            jnp.zeros((config["NUM_ENVS"]), dtype=bool),
            init_hstate,
            _rng,
            0,
        )
        if use_q:
            runner_state = (runner_state,replay_q.empty_buffer(config,obsv),0)
        if online_branch:
            if online_input is None:
                return runner_state
            return _update_step(*online_input)
        from training_time_limit import run_update_loop
        runner_state, metric = run_update_loop(
            _update_step,runner_state,config['NUM_UPDATES'],config.get('TRAINING_DEADLINE',0.))
        if use_q:
            runner_state = runner_state[0]
        return {"runner_state": runner_state, "metric": metric}

    return train


def run_ppo(config):
    config = {k.upper(): v for k, v in config.__dict__.items()}
    if (config.get('RESET_GRU_EVERY_STEP',False) or config.get('GRU_CONCAT_OBSERVATION',False)) and config.get('MEMORY_TYPE','gru')!='gru':
        raise ValueError('GRU reset/concatenation options require GRU memory')
    if config.get('MOTION_INPUTS',False) and config.get('MEMORY_TYPE','gru')!='gru':
        raise ValueError('Motion inputs currently support GRU memory only')
    from ppo_data_parallel import compile_train, validate_data_parallel
    parallel_devices = validate_data_parallel(config, jax.local_device_count())
    from ppo import _resolve_policy_checkpoint
    config['RESUME_FROM'],config['RESUME_STEP']=_resolve_policy_checkpoint(config.get('RESUME_FROM'))
    config['START_TIMESTEPS']=config['RESUME_STEP'] or 0
    if config.get('SRU_ACTOR_SKIP') and not config.get('SRU_GRU'):
        raise ValueError('sru_actor_skip requires the SRU policy')
    if config.get('SRU_RESIDUAL_PLACEMENT') and not config.get('SRU_GRU'):
        raise ValueError('sru_residual_placement requires the SRU policy')
    if config.get('SRU_GRU'):
        if (config['ENV_NAME'] != 'Craftax-Classic-Symbolic-v1' or config['MEMORY_TYPE'] != 'gru'
                or config['SYMBOLIC_ENCODER'] != 'mlp' or not config['GRU_CONCAT_OBSERVATION']
                or not config['MOTION_INPUTS'] or not (config['RESUME_FROM'] or config.get('SRU_RESIDUAL_ACTOR_CRITIC'))
                or config.get('WORLD_VIEW') not in (None, 'oracle_regions_16') or config.get('RESET_GRU_EVERY_STEP')):
            raise ValueError('SRU continuation requires the regular motion-input GRU-concat policy')
        if (not np.isfinite(config['SRU_GATE_LR']) or config['SRU_GATE_LR'] <= 0
                or not np.isfinite(config['SRU_IDENTITY_COEF']) or config['SRU_IDENTITY_COEF'] < 0
                or config['SRU_WARMUP_STEPS'] < 0):
            raise ValueError('Invalid SRU gate learning rate, identity penalty, or warmup')
    penalty = config.get('DEATH_PENALTY', 0.)
    lava_penalty=config.get('LAVA_PENALTY',0.)
    if not np.isfinite(lava_penalty) or lava_penalty<0:raise ValueError('lava_penalty must be finite and nonnegative')
    if lava_penalty and config['ENV_NAME']!='Craftax-Classic-Symbolic-v1':raise ValueError('Lava penalty requires Classic symbolic observations')
    if penalty and lava_penalty:raise ValueError('Choose either a general death penalty or a lava-only penalty')
    if not np.isfinite(penalty) or penalty < 0:
        raise ValueError('death_penalty must be finite and nonnegative')
    if penalty and config['ENV_NAME'] != 'Craftax-Classic-Symbolic-v1':
        raise ValueError('Death-penalty RNN experiment supports Classic symbolic observations')
    diamond_reward = config.get('DIAMOND_REWARD', 1.)
    if not np.isfinite(diamond_reward) or diamond_reward < 0:
        raise ValueError('diamond_reward must be finite and nonnegative')
    if diamond_reward != 1. and config['ENV_NAME'] != 'Craftax-Classic-Symbolic-v1':
        raise ValueError('Diamond-reward wrapper supports Classic symbolic observations')
    plant_reward = config.get('PLANT_REWARD', 1.)
    if not np.isfinite(plant_reward) or plant_reward < 0:
        raise ValueError('plant_reward must be finite and nonnegative')
    if (plant_reward != 1. or config.get('SYMBOLIC_ENCODER', 'mlp') == 'spatial') and config['ENV_NAME'] != 'Craftax-Classic-Symbolic-v1':
        raise ValueError('Plant reward and spatial encoder require Classic symbolic observations')
    if config.get('SYMBOLIC_ENCODER', 'mlp') == 'spatial' and config.get('MEMORY_TYPE', 'gru') != 'gru':
        raise ValueError('Spatial recurrent encoder currently supports GRU memory')
    if config['NUM_ENVS'] % config['NUM_MINIBATCHES']:
        raise ValueError('Recurrent minibatches must contain whole environment sequences')
    batch_size = config['NUM_ENVS']*config['NUM_STEPS']
    if config['TOTAL_TIMESTEPS'] < batch_size:
        raise ValueError('Training budget must contain at least one PPO update')
    config['SAVE_POLICY_MILESTONES'] = tuple(sorted(set(
        int(float(item)) for item in str(config.get('SAVE_POLICY_MILESTONES', '')).split(',')
        if item.strip() and config['START_TIMESTEPS'] < int(float(item)) < config['TOTAL_TIMESTEPS'])))
    config['POLICY_MAX_TO_KEEP'] = max(1, len(config['SAVE_POLICY_MILESTONES'])+1)
    if config['RESUME_FROM']:
        existing=sum(name.isdigit() for name in os.listdir(config['RESUME_FROM']))
        config['POLICY_MAX_TO_KEEP']=max(config['POLICY_MAX_TO_KEEP'],existing+len(config['SAVE_POLICY_MILESTONES'])+1)

    if config["USE_WANDB"]:
        wandb.init(
            project=config["WANDB_PROJECT"],
            entity=config["WANDB_ENTITY"],
            config=config,
            name=config.get("RUN_NAME") or config["ENV_NAME"]
            + "-PPO_RNN-"
            + str(int(config["TOTAL_TIMESTEPS"] // 1e6))
            + "M",
        )

    rng = jax.random.PRNGKey(config["SEED"])
    rngs = jax.random.split(rng, config["NUM_REPEATS"])

    train_jit = compile_train(config) if parallel_devices > 1 else jax.jit(make_train(config))
    t0 = time.time()
    if parallel_devices > 1:
        out = jax.tree.map(lambda x:x[None],train_jit(rngs[0]))
    elif config.get('TRAINING_DEADLINE',0.):
        if config['NUM_REPEATS']!=1:raise ValueError('Wall-clock capped training supports one repeat per process')
        out=jax.tree.map(lambda x:x[None],train_jit(rngs[0]))
    else:
        out = jax.vmap(train_jit)(rngs)
    jax.block_until_ready(out)
    if parallel_devices > 1:
        jax.effects_barrier()
    t1 = time.time()
    print("Time to run experiment", t1 - t0)
    completed_updates=int(np.asarray(out['runner_state'][-1][0]))
    executed_steps=completed_updates*config['NUM_ENVS']*config['NUM_STEPS']
    print('New environment steps:',executed_steps)
    print("SPS: ", executed_steps / (t1 - t0))

    if config["USE_WANDB"]:

        def _save_network(rs_index, dir_name):
            train_states = out["runner_state"][rs_index]
            train_state = jax.tree.map(lambda x: x[0], train_states)
            if parallel_devices > 1:
                from ppo_data_parallel import checkpoint_train_state
                train_state = checkpoint_train_state(train_state)
            orbax_checkpointer = PyTreeCheckpointer()
            options = CheckpointManagerOptions(max_to_keep=config['POLICY_MAX_TO_KEEP'], create=True)
            path = os.path.join(wandb.run.dir, dir_name)
            checkpoint_manager = CheckpointManager(path, orbax_checkpointer, options)
            print(f"saved runner state to {path}")
            save_args = orbax_utils.save_args_from_target(train_state)
            checkpoint_manager.save(
                config['START_TIMESTEPS']+executed_steps,
                train_state,
                save_kwargs={"save_args": save_args},
            )
            checkpoint_manager.wait_until_finished()

        if config["SAVE_POLICY"]:
            _save_network(0, "policies")
        wandb.summary['actual_training_steps']=config['START_TIMESTEPS']+executed_steps
        wandb.summary['wall_clock_limit_reached']=completed_updates<config['NUM_UPDATES']


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--env_name", type=str, default="Craftax-Symbolic-v1")
    parser.add_argument(
        "--num_envs",
        type=int,
        default=1024,
    )
    parser.add_argument("--total_timesteps", type=lambda x: int(float(x)), default=1e9)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument('--lr_horizon_timesteps',type=lambda x:int(float(x)),default=None,
        help='Optional annealing horizon, allowing continuation to stop without changing the original LR schedule.')
    parser.add_argument("--num_steps", type=int, default=64)
    parser.add_argument("--update_epochs", type=int, default=4)
    parser.add_argument("--num_minibatches", type=int, default=8)
    parser.add_argument('--data_parallel_devices', type=int, default=1,
                        help='Shard one recurrent PPO policy across 1, 2, or 4 visible devices; batch sizes remain global.')
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.8)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.01)
    parser.add_argument('--death_penalty', type=float, default=0.,
                        help='Additional death cost, including lava; excludes time-limit-only endings.')
    parser.add_argument('--diamond_reward', type=float, default=1.,
                        help='Total achievement reward for the FIRST diamond, replacing +1; other rewards unchanged.')
    parser.add_argument('--all22_terminal_bonus', type=float, help='End training episodes on all 22 and add this one-time bonus.')
    parser.add_argument('--plant_reward', type=float, default=1., help='Total FIRST eat-plant achievement reward.')
    parser.add_argument('--symbolic_encoder', choices=('mlp', 'spatial', 'spatial_map', 'map_mlp'), default='mlp')
    from ctec import DEFAULTS as CTEC_DEFAULTS
    parser.add_argument('--neural_map_channels',type=int,default=0)
    parser.add_argument('--neural_map_reset_every_step',action=argparse.BooleanOptionalAction,default=False)
    parser.add_argument('--map_survival_features',choices=('none','masked','enabled'),default='none')
    for name,value in CTEC_DEFAULTS.items():parser.add_argument('--'+name,type=type(value),default=value)
    parser.add_argument('--map_embedding_size',type=int,default=4)
    parser.add_argument('--map_view_size', type=int, default=33,
        help='Odd side length of the agent-centered remembered-terrain view; explicit actual odometry.')
    parser.add_argument('--training_deadline',type=float,default=0.,help='Unix-time deadline; stop after a PPO update and save actual progress.')
    parser.add_argument('--resume_from',type=str,default=None,help='Restore recurrent weights and optimizer; start fresh environment episodes.')
    parser.add_argument('--lava_penalty',type=float,default=0.,help='Additional cost only on terminal lava entry.')
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--activation", type=str, default="tanh")
    parser.add_argument(
        "--anneal_lr", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--seed", type=int, default=np.random.randint(2**31))
    parser.add_argument(
        "--use_wandb", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--save_policy", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument("--num_repeats", type=int, default=1)
    parser.add_argument('--run_name', type=str, default=None)
    parser.add_argument('--save_policy_milestones', type=str, default='')
    parser.add_argument("--layer_size", type=int, default=512)
    parser.add_argument('--memory_type',choices=['gru','transformer'],default='gru')
    parser.add_argument('--reset_gru_every_step',action=argparse.BooleanOptionalAction,default=False,
                        help='Matched no-history control: reset GRU before every observation in rollout and PPO replay.')
    parser.add_argument('--gru_concat_observation',action=argparse.BooleanOptionalAction,default=False,
                        help='Give actor/critic the current observation embedding concatenated with the GRU output.')
    parser.add_argument('--world_view',choices=('terrain','entities','local','oracle_regions_16'))
    parser.add_argument('--local_policy_init')
    parser.add_argument('--motion_inputs',action=argparse.BooleanOptionalAction,default=False,
                        help='Append previous action (17-way one-hot) and actual dx,dy; clear on episode resets.')
    parser.add_argument('--network_idbd_initial_alpha', type=float)
    parser.add_argument('--network_idbd_meta_rate', type=float)
    parser.add_argument('--q_replay_distribution',choices=('c51',))
    parser.add_argument('--looped_world_model',action='store_true')
    parser.add_argument('--q_replay_input',choices=('raw',))
    parser.add_argument('--q_replay_mode',choices=('control','guided'))
    parser.add_argument('--search_leaf_weight', type=float)
    parser.add_argument('--search_warmup_steps', type=int, default=2_000_000)
    parser.add_argument('--search_ramp_steps', type=int, default=8_000_000)
    parser.add_argument('--action_effect_mode', choices=('control', 'neural', 'rules'), default='control')
    parser.add_argument('--verified_planner', action='store_true')
    parser.add_argument('--branch_search', choices=('oracle','transformer'))
    parser.add_argument('--branch_model')
    parser.add_argument('--branch_examples')
    parser.add_argument('--mechanics_guidance', choices=('none', 'correct', 'shuffled'), default='none',
                        help='Add an observed-only symbolic action recommendation to the actor logits.')
    parser.add_argument('--effect_aux_only', action='store_true',
                        help='Train the neural action-effect predictor without adding its output to actor logits.')
    parser.add_argument('--effect_rule_init', choices=('random', 'one_literal'), default='random',
                        help='Initial literal selections for the learned rule clauses.')
    parser.add_argument('--effect_loss_coef', type=float, default=0.1)
    parser.add_argument('--sru_gru', action='store_true', help='Add an identity-initialized spatial gate to the pretrained GRU.')
    parser.add_argument('--sru_practice_bank')
    parser.add_argument('--sru_practice_probability', type=float, default=.1)
    parser.add_argument('--sru_practice_weight', type=float, default=1.)
    parser.add_argument('--sru_failure_replay', action='store_true', help='Weight and retry failed training worlds until an all-22 episode.')
    parser.add_argument('--sru_warmup_steps', type=int, default=0, help='Additional environment steps training only the SRU gate.')
    parser.add_argument('--sru_gate_lr', type=float, default=3e-5)
    parser.add_argument('--sru_actor_skip', action='store_true')
    parser.add_argument('--sru_residual_actor_critic', action='store_true')
    parser.add_argument('--sru_residual_placement', choices=('encoder', 'heads'))
    parser.add_argument('--sru_identity_coef', type=float, default=0.)
    parser.add_argument('--sru_map_coef', type=float, default=0.)
    parser.add_argument('--sru_lr_anneal_from', type=int, help='Absolute environment step where SRU rate decay starts.')
    parser.add_argument('--sru_lr_anneal_until', type=int, help='Absolute environment step where both SRU learning rates reach their floor.')
    parser.add_argument('--sru_lr_final_fraction', type=float, default=.1)
    parser.add_argument('--transformer_dim',type=int,default=256)
    parser.add_argument('--transformer_heads',type=int,default=4)
    parser.add_argument('--transformer_layers',type=int,default=2)
    parser.add_argument('--transformer_context',type=int,default=64)
    parser.add_argument("--wandb_project", type=str)
    parser.add_argument("--wandb_entity", type=str)
    parser.add_argument(
        "--use_optimistic_resets", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--optimistic_reset_ratio", type=int, default=16)

    args, rest_args = parser.parse_known_args(sys.argv[1:])
    if rest_args:
        raise ValueError(f"Unknown args {rest_args}")

    if args.seed is None:
        args.seed = np.random.randint(2**31)

    if args.jit:
        run_ppo(args)
    else:
        with jax.disable_jit():
            run_ppo(args)
