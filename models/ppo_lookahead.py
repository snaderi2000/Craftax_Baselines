"""Three-step receding-horizon search with a frozen recurrent PPO actor and critic."""

import jax
import jax.numpy as jnp


def _children(tree, width):
    """Give each action its parent state in parent-major order."""
    return jax.tree_util.tree_map(lambda array: jnp.repeat(array, width, axis=0), tree)


def _split_evaluation_stream(streams):
    split = jax.vmap(lambda key: jax.random.split(key, 3))(streams)
    return split[:, 0], split[:, 2]


def make_three_step_search(env, net, gamma=0.99, *, bootstrap=True, width=2):
    """Enumerate the top `width` actions at every node for three decision points.

    Each candidate shares the real future environment key for its depth. The
    first input stream is the evaluator's *unsplit* key for the current step.
    The caller supplies both the actor logits and the recurrent carry produced
    when it read the factual observation. The caller alone advances live play.
    Set bootstrap=False to score only the three observed game rewards.
    """
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("Expected a discount between zero and one")
    if width not in (2, 3, 4):
        raise ValueError("Expected search width 2, 3 or 4")
    batch_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))

    def choose(params, state, hidden_after_obs, root_logits, streams):
        batch = root_logits.shape[0]
        node_logits, node_hidden = root_logits, hidden_after_obs
        score = jnp.zeros(batch, dtype=root_logits.dtype)
        discount = jnp.ones_like(score)
        action_layers = []

        for depth in range(3):
            # top_k breaks exact logit ties by lower action ID.
            _, actions = jax.lax.top_k(node_logits, width)
            actions = actions.reshape(-1)
            branches = width ** (depth + 1)
            action_layers.append(actions.reshape(batch, branches))

            streams, env_keys = _split_evaluation_stream(streams)
            branch_keys = jnp.repeat(env_keys, branches, axis=0)
            observation, state, reward, done, _ = batch_step(
                branch_keys, _children(state, width), actions, env.default_params
            )
            if depth == 0:
                first_rewards = reward.reshape(batch, width)
                first_dones = done.reshape(batch, width)

            discount = _children(discount, width)
            score = _children(score, width) + jnp.where(discount > 0, discount * reward, 0)
            discount = jnp.where(done, 0, discount * gamma)
            # Each nonterminal imagined observation updates its own GRU carry.
            # Values and rewards beyond a terminal node have zero weight.
            if depth < 2 or bootstrap:
                node_hidden, distribution, values = net.apply(
                    params, _children(node_hidden, width), (observation[None], jnp.zeros_like(done)[None])
                )
                node_logits = distribution.logits[0]

        if bootstrap:
            score += jnp.where(discount > 0, discount * values[0], 0)
        leaf_scores = score.reshape(batch, width ** 3)
        # Leaves are ordered by the three policy ranks. argmax picks the
        # earliest maximum, giving lexicographic policy-rank tie-breaking.
        winner = jnp.argmax(leaf_scores, axis=1)
        row = jnp.arange(batch)
        root_rank = winner // (width ** 2)
        best_actions = jnp.stack(
            (action_layers[0][row, root_rank], action_layers[1][row, winner // width],
             action_layers[2][row, winner]), axis=-1
        )
        return best_actions[:, 0], {
            "root_actions": action_layers[0],
            "root_rewards": first_rewards,
            "root_dones": first_dones,
            "root_scores": leaf_scores.reshape(batch, width, width ** 2).max(axis=-1),
            "root_rank": root_rank,
            "best_actions": best_actions,
            "leaf_scores": leaf_scores,
            "best_score": leaf_scores[row, winner],
            "second_action": root_rank == 1,
            "immediate_reward": first_rewards[row, root_rank],
            "first_done": first_dones[row, root_rank],
        }

    return choose


def make_greedy_rollout_search(env, net, gamma=0.99, *, horizon=13, width=3):
    """Try each proposed first action, then follow recurrent greedy PPO on that branch."""
    if horizon < 1 or width < 1 or not 0 <= gamma <= 1:
        raise ValueError("Expected a positive horizon and width, and a discount in [0, 1]")
    batch_step = jax.vmap(env.step, in_axes=(0, 0, 0, None))

    def step(streams, state, actions):
        streams, env_keys = _split_evaluation_stream(streams)
        obs, state, reward, done, _ = batch_step(
            jnp.repeat(env_keys, width, axis=0), state, actions, env.default_params
        )
        return streams, state, obs, reward, done

    def choose(params, state, hidden_after_obs, root_logits, streams):
        _, actions = jax.lax.top_k(root_logits, width)
        streams, state, obs, first_reward, first_done = step(
            streams, _children(state, width), actions.reshape(-1)
        )
        discount = jnp.where(first_done, 0, jnp.asarray(gamma, first_reward.dtype))
        initial = streams, state, obs, _children(hidden_after_obs, width), first_reward, discount

        def advance(_, carry):
            streams, state, obs, hidden, score, discount = carry
            hidden, dist, _ = net.apply(
                params, hidden, (obs[None], jnp.zeros((1, len(obs)), dtype=bool))
            )
            actions = jnp.argmax(dist.logits[0], axis=-1)
            streams, state, obs, reward, done = step(streams, state, actions)
            score = score + jnp.where(discount > 0, discount * reward, 0)
            discount = jnp.where(done, 0, discount * gamma)
            return streams, state, obs, hidden, score, discount

        score = jax.lax.fori_loop(1, horizon, advance, initial)[4].reshape(actions.shape)
        rank = jnp.argmax(score, axis=1)
        rows = jnp.arange(actions.shape[0])
        return actions[rows, rank], dict(
            root_actions=actions, root_scores=score, root_rank=rank, best_score=score[rows, rank],
            root_rewards=first_reward.reshape(actions.shape), root_dones=first_done.reshape(actions.shape),
        )

    return choose


def select_planner_action(diagnostics, proposal, interface):
    """Hard selection, or redirect only a sampled proposal with a strictly inferior tested score."""
    actions = diagnostics["root_actions"]
    is_proposal = actions == proposal[:, None]
    tested_proposal = jnp.any(is_proposal, axis=1)
    best_rank = diagnostics["root_rank"]
    row = jnp.arange(len(proposal))
    proposal_rank = jnp.argmax(is_proposal, axis=1)
    worse = tested_proposal & (diagnostics["root_scores"][row, proposal_rank] < diagnostics["best_score"])
    if interface == "advice":
        chosen = jnp.where(worse, actions[row, best_rank], proposal)
    elif interface == "hard":
        chosen = actions[row, best_rank]
    else:
        raise ValueError(f"Unknown planner interface: {interface}")
    return chosen, tested_proposal, worse
