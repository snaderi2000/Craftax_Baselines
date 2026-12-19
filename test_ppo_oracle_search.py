"""Frozen PPO scalar-value and simulator-branch integration checks."""
import unittest
from types import SimpleNamespace
import jax
if not hasattr(jax,'tree'):
    jax.tree=SimpleNamespace(map=jax.tree_util.tree_map,leaves=jax.tree_util.tree_leaves,reduce=jax.tree_util.tree_reduce)
import jax.numpy as jnp
import numpy as np
from models.ppo_oracle_search import make_recurrent,search


class Network:
    def apply(self,params,obs):
        return SimpleNamespace(logits=jnp.zeros((len(obs),17))),jnp.full(len(obs),3.)


class Environment:
    default_params=None
    def step(self,key,state,action,params):
        return jnp.zeros(2),state+1,(action==2).astype(jnp.float32),action==3,{}


class PPOOracleTests(unittest.TestCase):
    def test_revisiting_stochastic_edge_reuses_the_sample(self):
        class RandomEnvironment:
            default_params = None

            def step(self, key, state, action, params):
                outcome = jax.random.uniform(key)
                return jnp.zeros(2), outcome, outcome, jnp.asarray(False), {}

        fn = make_recurrent(Network(), RandomEnvironment())
        root = dict(state=jnp.zeros(2), terminal=jnp.zeros(2, bool),
                    branch_key=jax.random.split(jax.random.PRNGKey(9), 2))
        actions = jnp.array([2, 3])
        first, child = fn({}, jax.random.PRNGKey(1), actions, root)
        revisit, _ = fn({}, jax.random.PRNGKey(2), actions, root)
        np.testing.assert_array_equal(first.reward, revisit.reward)
        sibling, _ = fn({}, jax.random.PRNGKey(1), actions[::-1], root)
        grandchild, _ = fn({}, jax.random.PRNGKey(1), actions, child)
        self.assertTrue(np.all(first.reward != sibling.reward))
        self.assertTrue(np.all(first.reward != grandchild.reward))

    def test_scalar_critic_values_and_terminal_bootstrap(self):
        fn=make_recurrent(Network(),Environment())
        root=dict(state=jnp.zeros(2,jnp.int32),terminal=jnp.zeros(2,bool),
                  branch_key=jax.random.split(jax.random.PRNGKey(9),2))
        out,child=fn({},jax.random.PRNGKey(1),jnp.array([2,3]),root)
        np.testing.assert_array_equal(out.reward,[1.,0.])
        np.testing.assert_array_equal(out.value,[3.,0.])
        np.testing.assert_allclose(out.discount,[.99,0.])
        out,next_child=fn({},jax.random.PRNGKey(2),jnp.array([2,2]),child)
        np.testing.assert_array_equal(out.reward,[1.,0.])
        np.testing.assert_array_equal(next_child['state'],[2,1])

    def test_search_improvement_coverage_depth_and_state_isolation(self):
        state=jnp.zeros(2,jnp.int32);obs=jnp.zeros((2,2))
        action,weights,stats=jax.jit(lambda s:search(Network(),{},Environment(),s,obs,
            jax.random.PRNGKey(3),64,1,17,0.))(state)
        np.testing.assert_array_equal(action,[2,2])
        np.testing.assert_allclose(weights.sum(-1),1.,atol=1e-6)
        np.testing.assert_array_equal(stats['root_actions_visited'],17.)
        np.testing.assert_array_equal(stats['max_depth_reached'],1.)
        np.testing.assert_array_equal(state,0)
        for value in stats.values():self.assertTrue(np.isfinite(value).all())

    def test_two_step_wood_collection_in_craftax(self):
        from craftax.craftax_env import make_craftax_env_from_name
        from craftax.craftax_classic.constants import Achievement, Action, BlockType

        class InteractPolicy:
            def apply(self, params, obs):
                logits = jnp.full((len(obs), 17), -10.)
                logits = logits.at[:, Action.DO.value].set(1.)
                logits = logits.at[:, Action.LEFT.value].set(0.)
                logits = logits.at[:, Action.RIGHT.value].set(0.)
                return SimpleNamespace(logits=logits), jnp.zeros(len(obs))

        env = make_craftax_env_from_name('Craftax-Classic-Symbolic-v1', auto_reset=False)
        _, initial = env.reset(jax.random.PRNGKey(91), env.default_params)
        y, x = initial.player_position
        grass = jnp.full_like(initial.map, BlockType.GRASS.value)
        states = [initial.replace(map=grass.at[y, x + dx].set(BlockType.TREE.value),
                                  player_direction=jnp.asarray(Action.UP.value))
                  for dx in (-1, 1)]
        state = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states)
        policy = InteractPolicy()

        @jax.jit
        def plan(state, key):
            obs = jax.vmap(env.get_obs)(state)
            return search(policy, {}, env, state, obs, key, 48, 2, 3, 0.)[0]

        step = jax.jit(jax.vmap(env.step, in_axes=(0, 0, 0, None)))
        for t, expected in enumerate(([Action.LEFT.value, Action.RIGHT.value],
                                      [Action.DO.value, Action.DO.value])):
            actions = plan(state, jax.random.PRNGKey(52 + t))
            np.testing.assert_array_equal(actions, expected)
            live_keys = jax.random.split(jax.random.PRNGKey(200 + t), 2)
            _, state, rewards, _, _ = step(live_keys, state, actions, env.default_params)
            np.testing.assert_allclose(rewards, [float(t)] * 2)
        np.testing.assert_array_equal(state.achievements[:, Achievement.COLLECT_WOOD.value], True)


if __name__=='__main__':unittest.main()
