"""Execute a traced Craftax transition as a typed program of JAX primitives.

The full simulator state, action, explicit random key and dynamic parameters
remain program inputs. A trace specializes the pytree structure, array shapes,
dtypes, and Python choices such as the static map size and mob capacities.
"""

from collections import Counter
from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import tree_util
from jax.extend.core import ClosedJaxpr


@dataclass(frozen=True, eq=False)
class ClassicTransitionProgram:
    closed_jaxpr: ClosedJaxpr
    input_tree: tree_util.PyTreeDef
    output_tree: tree_util.PyTreeDef

    @classmethod
    def from_function(cls, function, *example_args):
        """Trace once. Only the equations, literal constants and tree schemas survive."""
        closed, result_shapes = jax.make_jaxpr(function, return_shape=True)(*example_args)
        if closed.effects:
            raise ValueError(f"Expected a pure world transition, found effects {closed.effects}")
        return cls(closed, tree_util.tree_structure(example_args),
                   tree_util.tree_structure(result_shapes))

    @classmethod
    def trace(cls, example_state, params, static_params, *, example_key=None):
        """Construct the raw Classic Symbolic step program from the installed engine."""
        from craftax.craftax_classic.envs.craftax_symbolic_env import (
            CraftaxClassicSymbolicEnvNoAutoReset,
        )

        env = CraftaxClassicSymbolicEnvNoAutoReset(static_params)
        key = jax.random.PRNGKey(0) if example_key is None else example_key
        return cls.from_function(env.step_env, key, example_state, jnp.int32(0), params)

    def run(self, *args):
        """Interpret the saved equations. Can be wrapped in jit, vmap or scan."""
        leaves, structure = tree_util.tree_flatten(args)
        if structure != self.input_tree:
            raise ValueError("Input tree differs from the traced inputs")
        for position, (value, expected) in enumerate(zip(leaves, self.closed_jaxpr.in_avals)):
            actual = jax.core.get_aval(value)
            if actual.shape != expected.shape or actual.dtype != expected.dtype:
                raise ValueError(f"Input {position} expects {expected}, received {actual}")
        results = jax.core.eval_jaxpr(self.closed_jaxpr.jaxpr, self.closed_jaxpr.consts, *leaves)
        return tree_util.tree_unflatten(self.output_tree, results)

    def step_env(self, key, state, action, params):
        """Return public observation, complete next state, reward, done and info."""
        return self.run(key, state, action, params)

    def step(self, key, state, action, params):
        """Return the complete next state and reward of the no-autoreset step."""
        _, next_state, reward, _, _ = self.step_env(key, state, action, params)
        return next_state, reward

    def inventory(self):
        """Count primitive occurrences, including nested calls and loop bodies once per site."""
        counts = Counter()
        bodies = 0
        pending = [self.closed_jaxpr.jaxpr]
        while pending:
            body = pending.pop()
            bodies += 1
            for eqn in body.eqns:
                counts[eqn.primitive.name] += 1
                pending.extend(jax.core.jaxprs_in_params(eqn.params))
        return {
            "input_leaves": len(self.closed_jaxpr.in_avals),
            "output_leaves": len(self.closed_jaxpr.out_avals),
            "top_level_equations": len(self.closed_jaxpr.eqns),
            "jaxpr_bodies": bodies,
            "equations_including_nested": sum(counts.values()),
            "primitive_counts": dict(sorted(counts.items())),
        }
