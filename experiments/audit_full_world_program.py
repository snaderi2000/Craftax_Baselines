"""Check the executable Classic world program against its source environment on CPU."""
import argparse
from collections import Counter
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_classic.constants import Action, BlockType
from craftax.craftax_classic.envs.craftax_state import StaticEnvParams
from craftax.craftax_classic.envs.craftax_symbolic_env import CraftaxClassicSymbolicEnvNoAutoReset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.craftax_transition_program import ClassicTransitionProgram


RUN = ROOT / "concept_mapping/runs/full_world_transition_program_v1"
TRACE_SEED = 829300
WORLD_SEEDS = tuple(range(829310, 829318))
OUTPUTS = ("observation", "world_state", "reward", "terminal", "info")


def key(seed):
    return jax.random.PRNGKey(seed)


class StepAudit:
    def __init__(self, env, program):
        self.reference = env.step
        self.predict = jax.jit(program.step_env)
        self.cases = Counter()
        self.actions = Counter()
        self.elements = Counter()
        self.leaf_counts = {}

    def compare(self, seed, state, action, params, group, candidate_state=None):
        """The candidate can have its own rollout history."""
        action_id = jnp.int32(action.value)
        expected = self.reference(key(seed), state, action_id, params)
        actual = self.predict(key(seed), state if candidate_state is None else candidate_state, action_id, params)
        for name, left, right in zip(OUTPUTS, jax.device_get(expected), jax.device_get(actual), strict=True):
            expected_paths, structure = jax.tree_util.tree_flatten_with_path(left)
            actual_leaves, candidate_structure = jax.tree_util.tree_flatten(right)
            if structure != candidate_structure:
                raise AssertionError(f"{group}/{name} structure mismatch at seed {seed}")
            self.leaf_counts[name] = len(expected_paths)
            for (path, truth), proposal in zip(expected_paths, actual_leaves, strict=True):
                truth, proposal = np.asarray(truth), np.asarray(proposal)
                if (truth.dtype != proposal.dtype or truth.shape != proposal.shape or
                        truth.tobytes(order="C") != proposal.tobytes(order="C")):
                    location = jax.tree_util.keystr(path)
                    raise AssertionError(f"{group}/{name}{location} mismatch, key {seed}, {action.name}")
                self.elements[name] += truth.size
        self.cases[group] += 1
        self.actions[action.name] += 1
        return expected, actual

    def totals(self):
        return dict(transitions=sum(self.cases.values()), cases=self.cases, actions=self.actions,
                    leaves_per_step=self.leaf_counts, scalar_values_compared=self.elements,
                    comparison="Identical pytree structure, leaf shape, dtype, and row-major bytes")


def with_front(state, kind):
    y, x = map(int, state.player_position)
    return state.replace(player_direction=jnp.full_like(state.player_direction, Action.RIGHT.value),
                         map=state.map.at[y, x + 1].set(kind.value))


def fixtures(audit, base, params):
    y, x = map(int, base.player_position)
    workshop = with_front(base, BlockType.GRASS)
    tiles = workshop.map.at[y - 1, x].set(BlockType.CRAFTING_TABLE.value)
    tiles = tiles.at[y - 1, x + 1].set(BlockType.FURNACE.value)
    stocked = jax.tree_util.tree_map(lambda count: jnp.full_like(count, 4), base.inventory)
    workshop = workshop.replace(map=tiles, inventory=stocked)
    crafts = {}
    for action in Action:
        expected, _ = audit.compare(829500 + action.value, workshop, action, params, "stocked_workshop")
        if action.value >= Action.MAKE_WOOD_PICKAXE.value:
            tool = action.name.removeprefix("MAKE_").lower()
            after = int(getattr(expected[1].inventory, tool))
            assert after == 5, (action, after)
            crafts[action.name] = after
    placed = with_front(base, BlockType.PLANT)
    placed = placed.replace(
        growing_plants_positions=placed.growing_plants_positions.at[0].set(jnp.array([y, x + 1])),
        growing_plants_age=placed.growing_plants_age.at[0].set(599),
        growing_plants_mask=placed.growing_plants_mask.at[0].set(True),
    )
    grown, _ = audit.compare(829520, placed, Action.NOOP, params, "plant_ripens")
    assert int(grown[1].map[y, x + 1]) == BlockType.RIPE_PLANT.value
    diamond = with_front(workshop, BlockType.DIAMOND)
    mined, _ = audit.compare(829521, diamond, Action.DO, params, "diamond_mined")
    assert int(mined[1].inventory.diamond) == int(diamond.inventory.diamond) + 1
    lava = with_front(base, BlockType.LAVA)
    died, _ = audit.compare(829522, lava, Action.RIGHT, params, "lava_terminal")
    assert bool(died[3]) and int(died[1].player_health) == 0
    return dict(successful_crafts=crafts, ripe_plant=True, mined_diamond=True, lava_terminal=True)


def rng_witness(audit, base, params):
    state = with_front(base, BlockType.GRASS)
    examples = {}
    for seed in range(829550, 829650):
        result, _ = audit.compare(seed, state, Action.DO, params, "same_state_action_different_keys")
        count = int(result[1].inventory.sapling)
        examples.setdefault(count, dict(step_key_seed=seed, step_key=list(map(int, key(seed))),
                                        next_sapling_count=count, reward=float(result[2])))
        if len(examples) == 2:
            return dict(reset_seed=WORLD_SEEDS[0], action=Action.DO.name,
                        starting_saplings=int(state.inventory.sapling), target="GRASS",
                        outcomes=[examples[n] for n in sorted(examples)])
    raise AssertionError("No RNG-sensitive sapling gain in 100 trials")


def run():
    env = CraftaxClassicSymbolicEnvNoAutoReset()
    params = env.default_params
    _, example = env.reset(key(TRACE_SEED), params)
    program = ClassicTransitionProgram.trace(example, params, env.static_env_params)
    audit = StepAudit(env, program)
    varied = params.replace(day_length=67, max_timesteps=73, spawn_zombie_base_chance=0.4,
                            spawn_cow_chance=0.9, spawn_skeleton_chance=0.4)
    trajectories = []
    for ordinal, seed in enumerate(WORLD_SEEDS):
        configuration = varied if ordinal % 2 else params
        _, start = env.reset(key(seed), configuration)
        for action in Action:
            audit.compare(830000 + ordinal * 17 + action.value, start, action, configuration,
                          "each_action_from_same_start")
        ref_state = pred_state = start
        action_stream = np.random.default_rng(seed + 1200)
        terminated = False
        length = 0
        for t in range(96):
            action = Action(int(action_stream.integers(17)))
            expected, actual = audit.compare(831000 + ordinal * 100 + t, ref_state, action,
                                             configuration, "free_rollout", candidate_state=pred_state)
            ref_state, pred_state = expected[1], actual[1]
            length += 1
            terminated = bool(expected[3])
            if terminated:
                break
        trajectories.append(dict(reset_seed=seed, steps=length, terminated=terminated,
                                 varied_params=bool(ordinal % 2), achievements=int(ref_state.achievements.sum())))
    _, base = env.reset(key(WORLD_SEEDS[0]), params)
    staged = fixtures(audit, base, params)
    witness = rng_witness(audit, base, params)

    # Change an array capacity to exercise an independently traced static signature.
    alternate = CraftaxClassicSymbolicEnvNoAutoReset(StaticEnvParams(max_arrows=4))
    _, alt_example = alternate.reset(key(TRACE_SEED + 1), params)
    alt_program = ClassicTransitionProgram.trace(alt_example, params, alternate.static_env_params)
    alt_audit = StepAudit(alternate, alt_program)
    _, alt_start = alternate.reset(key(829701), params)
    for action in Action:
        alt_audit.compare(829720 + action.value, alt_start, action, params, "each_action_alt_capacity")
    assert set(audit.actions) == set(alt_audit.actions) == {action.name for action in Action}
    return dict(environment=env.name, platform=jax.default_backend(), craftax=version("craftax"),
                jax=version("jax"), trace_seed=TRACE_SEED, default_static=asdict(env.static_env_params),
                varied_runtime_parameters={k: v for k, v in asdict(varied).items() if v != getattr(params, k)},
                default_signature=audit.totals(), rollouts=trajectories, fixtures=staged,
                stochastic_witness=witness, alternative_signature=dict(static=asdict(alternate.static_env_params),
                    trace_seed=TRACE_SEED + 1, reset_seed=829701, scores=alt_audit.totals()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RUN / "audit.json")
    args = parser.parse_args()
    report = run()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(args.output)
    print("Exact transitions", report["default_signature"]["transitions"],
          "+", report["alternative_signature"]["scores"]["transitions"])
