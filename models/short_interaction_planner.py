"""Rerank frozen PPO actions using short, independently sampled game forecasts."""

import jax
import jax.numpy as jnp
from craftax.craftax_classic.constants import Achievement, Action, BlockType
from craftax.craftax_classic.game_logic import do_crafting, is_near_block

from models.ppo_lookahead import _children
from symbolic_map_memory import simulator_state


def _utility(state):
    raw = simulator_state(state)
    return (raw.achievements.sum(axis=-1)
            + 2 * raw.player_health
            + jnp.minimum(raw.player_drink, 6)
            + jnp.minimum(raw.player_food, 4)
            + jnp.minimum(raw.player_energy, 3))


def _tool_progress(raw):
    """Once ore is in hand, prefer moves that reduce an explicit recipe deficit."""
    table = jax.vmap(lambda s: is_near_block(s, BlockType.CRAFTING_TABLE.value))(raw)
    furnace = jax.vmap(lambda s: is_near_block(s, BlockType.FURNACE.value))(raw)
    inv = raw.inventory
    # Reserve one wood and one stone for the tool itself. A missing station
    # adds its placement materials and one further action to the deficit.
    return -(jnp.maximum(1 + 2 * ~table - inv.wood, 0) +
             jnp.maximum(1 + 1 * ~furnace - inv.stone, 0) +
             (inv.coal < 1).astype(jnp.int32) + ~table + ~furnace)


def _late_goals(raw, allow_sword):
    goals = raw.achievements
    return (goals[:, Achievement.MAKE_IRON_PICKAXE.value].astype(jnp.int32)
            + goals[:, Achievement.COLLECT_DIAMOND.value]
            + goals[:, Achievement.EAT_PLANT.value]
            + (allow_sword & goals[:, Achievement.MAKE_IRON_SWORD.value]))


def make_verified_bonus(env):
    """Return the finite 17-action logit bonus for a frozen simulator."""
    from models.craftax_transition_program import ClassicTransitionProgram

    key = jax.random.PRNGKey(0)
    _, example = jax.eval_shape(lambda k: env.reset(k, env.default_params), key)
    program = ClassicTransitionProgram.from_function(
        lambda k, s, a: env.step(k, s, a, env.default_params), key, example, jnp.int32(0))
    return make_interaction_planner(program, "verified_bonus")


def make_interaction_planner(program, mode="broad"):
    """Try every root move, and try DO after each of the four directional moves.

    Break ties by sampling from the original policy restricted to the best
    forecast score. All branches share one planning key per depth.
    """
    actions = jnp.array([a.value for a in Action], dtype=jnp.int32)
    directions = jnp.array([a.value for a in (Action.LEFT, Action.RIGHT, Action.UP, Action.DOWN)])
    step = jax.vmap(program.run)

    def restrict(state, logits, keys):
        batch, width = logits.shape
        if width != len(Action):
            raise ValueError("Expected one policy logit per Classic action")
        planning_keys = jax.vmap(lambda k: jax.random.split(jax.random.fold_in(k, 7123), 2))(keys)
        _, first, _, first_done, _ = step(jnp.repeat(planning_keys[:, 0], width, axis=0),
                                          _children(state, width), jnp.tile(actions, batch))
        alive = simulator_state(first).player_health.reshape(batch, width) > 0
        moves = jax.tree_util.tree_map(
            lambda v: v.reshape((batch, width, *v.shape[1:]))[:, directions].reshape(
                (batch * len(directions), *v.shape[1:])), first)
        _, after_do, _, _, _ = step(jnp.repeat(planning_keys[:, 1], len(directions), axis=0),
                                    moves, jnp.full(batch * len(directions), Action.DO.value, jnp.int32))
        continuable = ~first_done.reshape(batch, width)
        valid = continuable[:, directions] & (simulator_state(after_do).player_health.reshape(batch, len(directions)) > 0)
        if mode in ("late_goals", "verified", "verified_bonus"):
            here, next_state = simulator_state(state), simulator_state(first)
            has_pick = here.inventory.iron_pickaxe > 0
            baseline = _late_goals(here, has_pick)
            future_goals = _late_goals(next_state, jnp.repeat(has_pick, width)).reshape(batch, width)
            score = 8 * (future_goals - baseline[:, None])
            # Crafting runs before movement in the engine. A sleeping agent
            # cannot execute a craft. Verify the second move via that exact rule.
            craft = jax.vmap(lambda s: do_crafting(s, Action.MAKE_IRON_PICKAXE.value))(next_state)
            can_finish = ((craft.inventory.iron_pickaxe > next_state.inventory.iron_pickaxe)
                          & ~next_state.is_sleeping & (next_state.inventory.iron_pickaxe == 0))
            score += 4 * (can_finish.reshape(batch, width) & continuable)
            collected = _late_goals(simulator_state(after_do), jnp.repeat(has_pick, len(directions)))
            later = collected.reshape(batch, len(directions)) > future_goals[:, directions]
            score = score.at[:, directions].add(4 * (later & valid))
            if mode in ("verified", "verified_bonus"):
                score = jnp.where(alive, score, 0)
                if mode == "verified_bonus":
                    best = score.max(axis=-1, keepdims=True)
                    return 4 * ((best > 0) & (score == best)).astype(jnp.int8)
                return jnp.where(score == score.max(axis=-1, keepdims=True), logits, -jnp.inf)
            progress = _tool_progress(next_state).reshape(batch, width) - _tool_progress(here)[:, None]
            building = (~has_pick & (here.inventory.iron > 0))[:, None]
            keeps_ore = next_state.inventory.iron.reshape(batch, width) > 0
            score += jnp.where(building & keeps_ore, jnp.clip(progress, 0, 2), 0)
            score -= 100 * ~alive
            return jnp.where(score == score.max(axis=-1, keepdims=True), logits, -jnp.inf)
        score = _utility(first).reshape(batch, width) - _utility(state)[:, None]
        score = score - 100 * ~alive
        # The second move is optional. Only count its prospective improvement.
        interaction_gain = (_utility(after_do) - _utility(moves)).reshape(batch, len(directions))
        improvement = jnp.where(valid, jnp.maximum(interaction_gain, 0), 0)
        score = score.astype(jnp.float32).at[:, directions].add(0.75 * improvement)
        return jnp.where(score == score.max(axis=-1, keepdims=True), logits, -jnp.inf)

    return restrict
