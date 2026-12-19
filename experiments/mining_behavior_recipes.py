"""Ground inventory-producing actions and nearby landmarks using public observations.

The controller supplies the numeric slot it wants to gain. Four completed games
supply single-step examples. A separate controlled Craftax reset tests otherwise
ambiguous nearby tile types and ingredient omissions. The actor never receives
the generated state, replay action sequences, or resource names.
"""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from craftax.craftax_env import make_craftax_env_from_name

from experiments.prerequisite_encounters import INVENTORY_FIELDS


ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "concept_mapping/runs"
ARCHIVE = RUNS / "offline_transition_rules_v1"
TRACES = (
    RUNS / "sru_v3_xyt_14b_world_replays_seed271126/diamond_analysis/episode_trace.npz",
    ARCHIVE / "independent_episode_00.npz",
    ARCHIVE / "cross_policy_5b_ep00.npz",
    ARCHIVE / "cross_policy_5b_ep01.npz",
)
# The representation considers the eight publicly observed tiles around the actor.
RING = np.array([[-1, -1], [-1, 0], [-1, 1], [0, 1],
                 [1, 1], [1, 0], [1, -1], [0, -1]], dtype=np.int32)


@dataclass(frozen=True)
class Recipe:
    action: int
    landmarks: tuple
    costs: tuple
    evidence: dict


def _find_gains(slots):
    records = {slot: [] for slot in slots}
    nearby = Counter()
    for path in TRACES:
        with np.load(path, allow_pickle=False) as replay:
            obs = replay["obs"]
            actions = replay["act"][:len(obs) - 1]
        counts = np.rint(obs[:, 1323:1335] * 10).astype(int)
        deltas = np.diff(counts, axis=0)
        crop = obs[:-1, :1323].reshape(-1, 7, 9, 21)
        rings = crop[:, 3+RING[:, 0], 4+RING[:, 1], :17].argmax(axis=-1)
        nearby.update(dict(zip(*np.unique(rings, return_counts=True))))
        for slot in slots:
            for i in np.flatnonzero(deltas[:, slot] > 0):
                records[slot].append(dict(
                    trace=path.name, step=int(i), action=int(actions[i]),
                    delta=deltas[i].tolist(), ring=rings[i].tolist(),
                ))
    return records, nearby


def _probe_runner(seed):
    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", auto_reset=False)
    reset, step_key = jax.random.split(jax.random.PRNGKey(seed))
    _, base = env.reset(reset, env.default_params)
    around = base.player_position + jnp.asarray(RING)

    def one(action, ring, counts):
        state = base.replace(
            map=base.map.at[around[:, 0], around[:, 1]].set(ring),
            inventory=base.inventory.replace(**dict(zip(INVENTORY_FIELDS, counts))),
        )
        before = env.get_obs(state)
        after, _, _, done, _ = env.step(step_key, state, action, env.default_params)
        before_counts = jnp.rint(before[1323:1335] * 10).astype(jnp.int32)
        after_counts = jnp.rint(after[1323:1335] * 10).astype(jnp.int32)
        observed_ring = before[:1323].reshape(7, 9, 21)[3+RING[:, 0], 4+RING[:, 1], :17].argmax(-1)
        valid = jnp.all(observed_ring == ring) & jnp.all(before_counts == counts) & ~done
        return after_counts - before_counts, valid

    return jax.jit(jax.vmap(one, in_axes=(None, 0, 0)))


def _learn_recipe(slot, records, nearby, seed, probe):
    if not records:
        raise ValueError(f"No demonstrated inventory gain for slot {slot}")
    signatures = {(r["action"], tuple(r["delta"])) for r in records}
    if len(signatures) != 1:
        raise ValueError(f"Ambiguous production actions/effects for slot {slot}: {signatures}")
    action, delta = signatures.pop()
    costs = np.maximum(-np.array(delta), 0).astype(np.int32)
    common = sorted(set.intersection(*(set(r["ring"]) for r in records)))
    filler = next(int(tile) for tile, _ in nearby.most_common() if tile not in common)
    subsets = [combo for k in range(len(common)+1) for combo in combinations(common, k)]
    ingredients = np.flatnonzero(costs)

    def simulate(trials):
        rings, inventories = [], []
        for subset, inventory in trials:
            ring = np.full(8, filler, dtype=np.int32)
            # Include a diagonal offset to cover the eight-neighbor interpretation.
            ring[:len(subset)] = subset
            rings.append(ring)
            inventories.append(inventory)
        deltas, valid = probe(jnp.int32(action), jnp.asarray(rings), jnp.asarray(inventories))
        if not np.asarray(valid).all():
            raise ValueError("Unmatched or terminal single-step crafting fixture")
        return np.asarray(deltas)

    station_deltas = simulate([(subset, costs) for subset in subsets])
    success = (station_deltas == delta).all(axis=1).tolist()
    if not np.array_equal(success, station_deltas[:, slot] > 0):
        raise ValueError("Station tests yielded multiple ways to produce the item")
    # Fit a conjunction over anonymous neighboring tile IDs to the full small
    # counterfactual table. Require a unique explanation before exporting it.
    possible = [
        guard for guard in subsets
        if all((set(guard) <= set(offered)) == ok
               for offered, ok in zip(subsets, success))
    ]
    if len(possible) != 1:
        raise ValueError(f"Station contrasts did not yield a unique conjunction: {possible}")
    landmarks = possible[0]
    omissions = []
    for ingredient in ingredients:
        reduced = costs.copy()
        reduced[ingredient] -= 1
        omissions.append((landmarks, reduced))
    outcomes = (simulate(omissions)[:, slot] > 0).tolist() if omissions else []
    if any(outcomes):
        raise ValueError("Demonstrated material consumption disagrees with omission trials")
    evidence = dict(
        archive_positives=records, consumed_counts=costs.tolist(),
        contrast_world=seed, filler_tile=filler, common_candidate_tiles=common,
        landmark_probes=[dict(tile_ids=list(subset), joint_effect=happened)
                         for subset, happened in zip(subsets, success)],
        ingredient_omission_probes=[dict(removed_one_from_slot=int(item), gained_tool=happened)
                                    for item, happened in zip(ingredients, outcomes)],
    )
    return Recipe(action, landmarks, tuple(costs.tolist()), evidence)


def learn_recipes(tool_slots, *, contrast_seed=51001):
    """Return an action, nearby tile conjunction and observed costs per requested slot."""
    slots = tuple(dict.fromkeys(int(slot) for slot in tool_slots))
    records, nearby = _find_gains(slots)
    with jax.default_device(jax.devices("cpu")[0]):
        probe = _probe_runner(contrast_seed)
        return {slot: _learn_recipe(slot, records[slot], nearby, contrast_seed, probe)
                for slot in slots}
