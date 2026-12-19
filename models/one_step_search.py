"""Score each Craftax action with an independent simulator draw and a learned value."""
import distrax
import jax
import jax.numpy as jnp


def make_search_env(env, cfg):
    """Use the training reward when ranking imagined transitions at evaluation."""
    from wrappers import ClassicDeathPenaltyWrapper, ClassicLavaPenaltyWrapper

    if cfg.get("DEATH_PENALTY", 0.):
        env = ClassicDeathPenaltyWrapper(env, cfg["DEATH_PENALTY"])
    if cfg.get("LAVA_PENALTY", 0.):
        env = ClassicLavaPenaltyWrapper(env, cfg["LAVA_PENALTY"])
    return env


def leaf_weight(cfg, steps):
    warmup = cfg.get("SEARCH_WARMUP_STEPS", 2_000_000)
    ramp = cfg.get("SEARCH_RAMP_STEPS", 8_000_000)
    return cfg["SEARCH_LEAF_WEIGHT"] * jnp.clip((steps - warmup) / max(ramp, 1), 0., 1.)


def with_search_bias(policy, bias):
    return distrax.Categorical(logits=policy.logits + bias)


def search_bias(env, network, params, hidden, state, keys, cfg, weight):
    """Return a bounded policy bias with full support over all 17 actions.

    Alternative actions share the same sampled scenario per environment. The
    caller supplies keys independent of the actual environment transition.
    """
    count = keys.shape[0]
    actions = env.action_space(env.default_params).n

    def branch(action):
        obs, _, reward, done, _ = jax.vmap(env.step, (0, 0, 0, None))(
            keys, state, jnp.full((count,), action), env.default_params)
        return obs, reward, done

    obs, reward, done = jax.vmap(branch)(jnp.arange(actions))
    reward = reward - reward.mean(axis=0)
    if cfg["SEARCH_LEAF_WEIGHT"] == 0.:
        return jax.lax.stop_gradient((2. * reward).T)

    def evaluate_leaf(_):
        repeated = jax.tree_util.tree_map(
            lambda x: jnp.broadcast_to(x, (actions, *x.shape)).reshape(actions * count, *x.shape[1:]),
            hidden)
        leaves = obs.reshape(1, actions * count, *obs.shape[2:])
        _, _, values = network.apply(params, repeated, (leaves, jnp.zeros((1, actions * count), bool)))
        future = jnp.where(done, 0., values.reshape(actions, count))
        centered = cfg.get("GAMMA", .99) * weight * (future - future.mean(axis=0))
        return jnp.clip(centered, -.5, .5)

    leaf = jax.lax.cond(weight > 0., evaluate_leaf, lambda _: jnp.zeros_like(reward), None)
    return jax.lax.stop_gradient((2. * (reward + leaf)).T)


def rollout_search_bias(env, network, params, hidden, state, keys, cfg, weight, depth):
    """Branch on the first action and follow the greedy actor inside each branch."""
    if depth == 1:
        return search_bias(env, network, params, hidden, state, keys, cfg, weight)

    count = keys.shape[0]
    actions = env.action_space(env.default_params).n
    gamma = cfg.get("GAMMA", .99)
    batch = actions * count

    def repeat_branches(x):
        return jnp.broadcast_to(x, (actions, *x.shape)).reshape(batch, *x.shape[1:])

    step = jax.vmap(env.step, (0, 0, 0, None))
    first = jnp.repeat(jnp.arange(actions), count)
    state = jax.tree_util.tree_map(repeat_branches, state)
    hidden = jax.tree_util.tree_map(repeat_branches, hidden)
    obs, state, rewards, ended, _ = step(repeat_branches(keys), state, first, env.default_params)
    resets = jnp.zeros((1, batch), dtype=bool)

    def continue_branch(index, carry):
        obs, state, hidden, rewards, ended = carry
        hidden, pi, _ = network.apply(params, hidden, (obs[None], resets))
        moves = jnp.argmax(pi.logits[0], axis=-1)
        subkeys = jax.vmap(lambda key: jax.random.fold_in(key, index))(keys)
        obs, state, reward, terminal, _ = step(repeat_branches(subkeys), state, moves, env.default_params)
        rewards = rewards + gamma ** index * jnp.where(ended, 0., reward)
        return obs, state, hidden, rewards, ended | terminal

    obs, _, hidden, rewards, ended = jax.lax.fori_loop(
        1, depth, continue_branch, (obs, state, hidden, rewards, ended))
    _, _, values = network.apply(params, hidden, (obs[None], resets))
    rewards = rewards.reshape(actions, count)
    future = jnp.where(ended, 0., values[0]).reshape(actions, count)
    continuation = (gamma ** depth) * weight * (future - future.mean(axis=0))
    bias = 2. * (rewards - rewards.mean(axis=0) + jnp.clip(continuation, -.5, .5))
    return jax.lax.stop_gradient(bias.T)
