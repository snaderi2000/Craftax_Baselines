"""Compare the batched search to serial enumeration of each ranked action prefix."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys
from typing import NamedTuple

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.ppo_lookahead import make_three_step_search

STUDY = ROOT / "concept_mapping/runs/ppo_100m_keyed_lookahead"
BASELINE = ROOT / "concept_mapping/runs/mechanics_oracle_100m/seed50/control/gru"
GAMMA = 0.99


def rank_two(logits):
    return np.argsort(-np.asarray(logits), kind="stable")[:2]


def reference_tree(env, net, params, root_state, hidden, logits, stream, bootstrap):
    """Walk eight paths in Python. Masked postterminal moves never run here."""
    env_keys = []
    for _ in range(3):
        stream, _, actual_key = jax.random.split(stream, 3)
        env_keys.append(actual_key)
    step = jax.jit(lambda key, s, a: env.step(key, s, a, env.default_params)[:4])
    actor = jax.jit(lambda h, o: net.apply(params, h, (o[None, None], jnp.zeros((1, 1), bool))))
    results = []
    for ranks in itertools.product((0, 1), repeat=3):
        score, acts, values, terminal = 0., [], [], False
        state, carry, pr = root_state, hidden, logits
        for depth, rank in enumerate(ranks):
            a = int(rank_two(pr)[rank])
            acts.append(a)
            obs, state, reward, done = step(env_keys[depth], state, jnp.int32(a))
            values.append(float(reward))
            score += GAMMA**depth * float(reward)
            terminal = bool(done)
            if terminal:
                break
            carry, distribution, leaf_value = actor(carry, obs)
            pr = distribution.logits[0, 0]
            if depth == 2 and bootstrap:
                score += GAMMA**3 * float(leaf_value[0, 0])
        results.append(dict(actions=acts, rewards=values, terminal=terminal,
                            terminal_on_first=terminal and len(acts) == 1, score=score))
    return results


def check(env, net, params, states, hidden, logits, streams, labels, bootstrap):
    def batch(items):
        return jax.tree.map(lambda *a: jnp.stack(a), *items)

    choose = jax.jit(make_three_step_search(env, net, GAMMA, bootstrap=bootstrap))
    actions, diag = jax.device_get(choose(params, batch(states), hidden, logits, jnp.stack(streams)))
    reports = {}
    for lane, (label, state, stream) in enumerate(zip(labels, states, streams, strict=True)):
        carry = jax.tree.map(lambda x: x[lane:lane+1], hidden)
        paths = reference_tree(env, net, params, state, carry, logits[lane], stream, bootstrap)
        expected_scores = np.array([node["score"] for node in paths])
        choice = paths[expected_scores.argmax()]
        np.testing.assert_allclose(diag["leaf_scores"][lane], expected_scores, rtol=1e-5, atol=5e-5)
        np.testing.assert_allclose(diag["root_scores"][lane], expected_scores.reshape(2, 4).max(-1),
                                   rtol=1e-5, atol=5e-5)
        np.testing.assert_array_equal(diag["root_actions"][lane], rank_two(logits[lane]))
        np.testing.assert_array_equal(diag["best_actions"][lane][:len(choice["actions"])], choice["actions"])
        assert int(actions[lane]) == choice["actions"][0]
        assert bool(diag["first_done"][lane]) == choice["terminal_on_first"]
        np.testing.assert_allclose(diag["immediate_reward"][lane], choice["rewards"][0], atol=1e-6)
        reports[label] = dict(root_actions=rank_two(logits[lane]).tolist(), selected=choice["actions"],
                              winning_score=float(diag["best_score"][lane]),
                              max_leaf_error=float(np.max(abs(diag["leaf_scores"][lane] - expected_scores))),
                              terminal_at_root=choice["terminal_on_first"])
    return reports


class Distribution(NamedTuple):
    logits: jax.Array


class ProbeEnv:
    default_params = None

    def step(self, key, state, action, params):
        case, depth, last = state
        draw = jax.random.randint(key, (), 0, 7)
        token = (2 * last + action + draw) % 9
        done = ((case == 1) & (depth == 0)) | ((case == 2) & (depth == 1) & (action % 2 == 0))
        # A future reward and leaf value on an already ended lane must be ignored.
        reward = jnp.where((case == 0) | (case == 4), 0.,
                           jnp.where((case == 1) & (depth > 0), 1000., token * .3))
        successor = jnp.stack((case, depth + 1, token))
        return successor, successor, reward, done, {}


class ProbeActor:
    def apply(self, params, carry, x):
        observations, _ = x
        h = (carry[:, 0] * 3 + observations[0, :, 2]) % 11
        fav = h.astype(jnp.int32) % 5
        scores = -jnp.abs(jnp.arange(5)[None, :] - fav[:, None]).astype(jnp.float32)
        tie = observations[0, :, 0] == 0
        scores = jnp.where(tie[:, None], jnp.zeros_like(scores), scores)
        values = jnp.where(tie, 0., h * .7 + 3. * observations[0, :, 1])
        return h[:, None], Distribution(scores[None]), values[None]


def probe_audit(bootstrap):
    states = [jnp.array([case, 0, 0], dtype=jnp.int32) for case in range(4)]
    hidden = jnp.array([[0.], [4.], [5.], [1.]])
    logits = jnp.array([[0, 0, 0, 0, 0], [1, 0, 3, 2, -1], [0, 2, 1, 1, -1], [1, 0, 4, 2, 0]],
                       dtype=jnp.float32)
    labels = ["exact_tie", "terminal_at_first_step", "intermediate_terminations", "recurrent_history"]
    if not bootstrap:
        # This lane has zero rewards for every action and a nonconstant leaf
        # value. The reward-only search must ignore the critic to resolve the tie.
        states.append(jnp.array([4, 0, 0], dtype=jnp.int32))
        hidden = jnp.concatenate((hidden, jnp.array([[2.]])))
        logits = jnp.concatenate((logits, jnp.array([[3., 1., 4., 0., 0.]])))
        labels.append("zero_rewards_nonconstant_critic")
    streams = [jax.random.PRNGKey(325460 + i) for i in range(len(states))]
    result = check(ProbeEnv(), ProbeActor(), None, states, hidden, logits, streams, labels, bootstrap)
    assert result["exact_tie"]["selected"] == [0, 0, 0]
    assert result["terminal_at_first_step"]["terminal_at_root"]
    if not bootstrap:
        rewards_only = result["zero_rewards_nonconstant_critic"]
        assert rewards_only["selected"][0] == rewards_only["root_actions"][0]
        assert rewards_only["winning_score"] == 0.
    return result


def craftax_audit(bootstrap):
    from craftax.craftax_env import make_craftax_env_from_name
    from evaluate_reward_shaped_ppo import load_frozen_params
    from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry
    from symbolic_motion_inputs import with_motion_inputs

    cfg = json.loads((BASELINE / "inference_config.json").read_text())
    checkpoint = json.loads((BASELINE / "progress.json").read_text())["final_checkpoint"]
    weights = load_frozen_params(checkpoint)
    env = with_motion_inputs(make_craftax_env_from_name(cfg["ENV_NAME"], False), cfg)
    policy = ActorCriticRNN(17, cfg)
    obs, state = env.reset(jax.random.PRNGKey(61190), env.default_params)
    carry = initialize_recurrent_carry(1, cfg)
    for n, action in enumerate((1, 2, 5, 1)):
        carry, _, _ = policy.apply(weights, carry, (obs[None, None], jnp.zeros((1,1), bool)))
        obs, state, _, done, _ = env.step(jax.random.PRNGKey(61191+n), state, jnp.int32(action), env.default_params)
        assert not bool(done)
    terminal_state = state.replace(env_state=state.env_state.replace(
        timestep=jnp.int32(env.default_params.max_timesteps - 1)))
    root_carry, pi, _ = policy.apply(weights, carry, (obs[None,None], jnp.zeros((1,1), bool)))
    return check(env, policy, weights, [state, terminal_state],
                 jax.tree.map(lambda x: jnp.repeat(x, 2, axis=0), root_carry),
                 jnp.repeat(pi.logits[0], 2, axis=0),
                 [jax.random.PRNGKey(61200), jax.random.PRNGKey(61201)],
                 ["unmodified_game_after_four_actions", "one_step_before_timeout"], bootstrap)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--without-critic", action="store_true")
    args = parser.parse_args()
    findings = {"synthetic": probe_audit(not args.without_critic)}
    print(json.dumps(findings), flush=True)
    if not args.probe_only:
        findings["frozen_100m_real_engine"] = craftax_audit(not args.without_critic)
        STUDY.mkdir(exist_ok=True, parents=True)
        filename = "planner_audit_reward_only.json" if args.without_critic else "planner_audit.json"
        (STUDY / filename).write_text(json.dumps(findings, indent=2) + "\n")
        print(json.dumps(findings["frozen_100m_real_engine"]), flush=True)
