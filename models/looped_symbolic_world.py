"""Action-conditioned, one-step Classic dynamics with a weight-tied transformer."""
import flax.linen as nn
from flax.core import copy
from flax.training.train_state import TrainState
import jax
import jax.numpy as jnp
import optax


ROWS, COLS, TERRAIN, ENTITIES = 7, 9, 17, 4
MAP_SIZE = ROWS * COLS * (TERRAIN + ENTITIES)
OBS_SIZE = MAP_SIZE + 22
WIDTH = 32


class Refinement(nn.Module):
    @nn.compact
    def __call__(self, tokens, mask):
        normalized = nn.LayerNorm()(tokens)
        attended = nn.MultiHeadDotProductAttention(num_heads=4, qkv_features=WIDTH)(
            normalized, mask=mask)
        tokens = tokens + attended
        hidden = nn.gelu(nn.Dense(2 * WIDTH)(nn.LayerNorm()(tokens)))
        return tokens + nn.Dense(WIDTH)(hidden)


class SymbolicWorld(nn.Module):
    loops: int = 3

    @nn.compact
    def __call__(self, obs, actions, *, decode=False):
        rows = obs[..., :MAP_SIZE].reshape((*obs.shape[:-1], ROWS, -1))
        rows = nn.Dense(WIDTH, name='row')(rows)
        rows += self.param('row_position', nn.initializers.normal(.02), (ROWS,WIDTH))
        player = nn.Dense(WIDTH, name='player')(obs[..., MAP_SIZE:OBS_SIZE])
        action_tokens = nn.Embed(17, WIDTH, name='action')(actions)
        tokens = jnp.concatenate((rows, player[..., None, :], action_tokens), axis=-2)
        ids = jnp.arange(tokens.shape[-2])
        # Each action sees the shared observation and itself. Factual-action
        # training therefore computes the same branch as all-action inference.
        mask = (ids[None, :] <= ROWS) | (ids[:, None] == ids[None, :])
        block = Refinement(name='shared_block')
        for _ in range(self.loops):
            tokens = block(tokens, mask)
        latent = nn.LayerNorm()(tokens[..., ROWS + 1:, :])
        outcome = nn.Dense(2, name='reward_done')(latent)
        model_features = jnp.concatenate((latent, outcome[..., :1],
                                           jax.nn.sigmoid(outcome[..., 1:])), axis=-1)
        if decode or self.is_initializing():
            symbols = nn.Dense(OBS_SIZE, name='next_observation')(latent)
            if decode:
                return symbols, outcome
        return model_features


class WorldTrainState(TrainState):
    world_opt: tuple


optimizer = optax.chain(optax.clip_by_global_norm(1.), optax.adam(3e-4))


def losses(params, obs, actions, successors, rewards, done):
    prediction, outcome = SymbolicWorld().apply({'params': params}, obs, actions[:,None], decode=True)
    prediction, outcome = prediction[:,0], outcome[:,0]
    live = ~done

    def nonterminal_mean(values):
        return jnp.where(live, values, 0.).sum() / jnp.maximum(live.sum(), 1)

    grid = prediction[:, :MAP_SIZE].reshape((-1,ROWS*COLS,TERRAIN+ENTITIES))
    truth = successors[:, :MAP_SIZE].reshape(grid.shape)
    terrain = jnp.argmax(truth[..., :TERRAIN], axis=-1)
    terrain_logits = grid[..., :TERRAIN]
    terrain_loss = -(jax.nn.log_softmax(terrain_logits) * truth[..., :TERRAIN]).sum(-1)
    mob_loss = optax.sigmoid_binary_cross_entropy(grid[..., TERRAIN:], truth[..., TERRAIN:])
    stats, labels = prediction[:, MAP_SIZE:], successors[:, MAP_SIZE:]
    # The 22 attributes are 16 inventory/vital values, four directions, light and sleep.
    stats_loss = jnp.square(stats[:,:16]-labels[:,:16]).mean(-1) + jnp.square(stats[:,20]-labels[:,20])
    stats_loss += -(jax.nn.log_softmax(stats[:,16:20]) * labels[:,16:20]).sum(-1)
    stats_loss += optax.sigmoid_binary_cross_entropy(stats[:,21], labels[:,21])
    state_loss = nonterminal_mean(terrain_loss.mean(-1) + mob_loss.mean((-1,-2)) + stats_loss)
    reward_loss = optax.huber_loss(outcome[:,0], rewards).mean()
    end_loss = optax.sigmoid_binary_cross_entropy(outcome[:,1], done.astype(jnp.float32)).mean()
    correct = terrain_logits.argmax(-1) == terrain
    old = obs[:, :MAP_SIZE].reshape(grid.shape)[...,:TERRAIN].argmax(-1)
    changed = (old != terrain) & live[:,None]
    metrics = {'training/wm_terrain_accuracy': nonterminal_mean(correct.mean(-1)),
               'training/wm_changed_hits': (correct & changed).sum(),
               'training/wm_changed_count': changed.sum(),
               'training/wm_observation_loss': state_loss, 'training/wm_reward_loss': reward_loss,
               'training/wm_end_loss': end_loss}
    return state_loss + reward_loss + end_loss, metrics


def update(state, traj, last_obs, last_done, key):
    # Sample genuine one-step pairs from all time indices, including the final
    # rollout step. At episode boundaries only reward and termination have labels.
    t, n = traj.action.shape
    successor = jnp.concatenate((traj.obs[1:], last_obs[None]))
    terminal = jnp.concatenate((traj.done[1:], last_done[None]))
    params = state.params['params']['symbolic_world']
    # Measure generalization to the newly collected batch before fitting it.
    check_key, train_key = jax.random.split(key)
    check = jax.random.randint(check_key,(1024,),0,t*n)
    ti, ni = check // n, check % n
    obs, act = traj.obs[ti,ni], traj.action[ti,ni]
    labels = (successor[ti,ni],traj.reward[ti,ni],terminal[ti,ni])
    check_loss, check_metrics = losses(params,obs,act,*labels)
    shuffled_loss, _ = losses(params,obs,jnp.roll(act,1),*labels)
    def step(carry, rng):
        params, opt_state = carry
        ids = jax.random.randint(rng,(512,),0,t*n)
        ti, ni = ids // n, ids % n
        (_, metrics), grads = jax.value_and_grad(losses,has_aux=True)(
            params,traj.obs[ti,ni],traj.action[ti,ni],successor[ti,ni],traj.reward[ti,ni],terminal[ti,ni])
        updates,opt_state = optimizer.update(grads,opt_state,params)
        return (optax.apply_updates(params,updates),opt_state),metrics
    (params,opt_state),metrics = jax.lax.scan(step,(params,state.world_opt),jax.random.split(train_key,8))
    metrics['training/wm_changed_terrain_accuracy'] = (
        metrics.pop('training/wm_changed_hits').sum() / jnp.maximum(metrics.pop('training/wm_changed_count').sum(),1))
    metrics['training/wm_preupdate_loss'] = check_loss
    metrics['training/wm_shuffled_minus_true_loss'] = shuffled_loss - check_loss
    metrics['training/wm_preupdate_changed_accuracy'] = (
        check_metrics['training/wm_changed_hits'] / jnp.maximum(check_metrics['training/wm_changed_count'],1))
    weights = copy(state.params,{'params':copy(state.params['params'],{'symbolic_world':params})})
    return state.replace(params=weights,world_opt=opt_state),jax.tree.map(jnp.mean,metrics)
