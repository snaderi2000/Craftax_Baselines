"""Audit standard Craftax Classic evaluation panels for inaccessible wood."""
import argparse
import csv
import json
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import jax
import numpy as np
from scipy import ndimage

from craftax.craftax_classic.constants import SOLID_BLOCKS, BlockType
from craftax.craftax_env import make_craftax_env_from_name

CROSS = ndimage.generate_binary_structure(2, 1)
# The original rules offer no way to remove these barriers before obtaining wood.
WOOD_GATED_BOUNDARY = {"STONE", "COAL", "IRON", "DIAMOND", "WATER", "LAVA"}


def inspect_spawn(tiles, position, solid):
    spawn = np.zeros(tiles.shape, dtype=bool)
    spawn[tuple(position)] = True
    walkable = ~np.isin(tiles, solid)
    assert walkable[tuple(position)], "Expected a safe spawn tile"
    reachable = ndimage.binary_propagation(spawn, structure=CROSS, mask=walkable)
    edge = ndimage.binary_dilation(reachable, structure=CROSS) & ~reachable
    boundary = dict(Counter(BlockType(int(tile)).name for tile in tiles[edge]))
    trees = tiles == BlockType.TREE.value
    starting_trees = int(np.count_nonzero(trees & (reachable | edge)))
    # Keep the certificate away from the map boundary, where an interaction
    # can use a negative JAX index even though movement checks bounds.
    touches_border = (reachable[[0, -1], :].any() or reachable[:, [0, -1]].any())
    sealed = starting_trees == 0 and not touches_border and set(boundary) <= WOOD_GATED_BOUNDARY
    return dict(spawn=position.tolist(), safe_tiles=int(reachable.sum()),
                map_trees=int(np.count_nonzero(trees)), starting_trees=starting_trees,
                boundary=boundary, no_starting_tree=starting_trees == 0,
                sealed_without_wood=sealed)


def parse_flag(value):
    return {"True": True, "False": False, "1": True, "0": False}[value]


def load_panel(folder):
    summary = json.loads((folder / "summary.json").read_text())
    assert summary["maps"] == "original Classic generator"
    assert summary["reset"] == "independent standard resets" and summary["world_seeds_file"] is None
    assert summary["max_episode_steps"] == 10_000
    with (folder / "episodes.csv").open() as f:
        rows = {int(row["episode"]): row for row in csv.DictReader(f)}
    assert sorted(rows) == list(range(summary["episodes"]))
    wins = {i for i, r in rows.items() if parse_flag(r["all_22"])}
    assert np.isclose(100 * len(wins) / len(rows), summary["all_22_success_pct"])
    return summary, rows, wins


def run(primary, comparisons, out):
    config, rows, wins = load_panel(primary)
    seed = config["evaluation_seed"]
    count = config["episodes"]
    losses = set(rows) - wins
    union = set(wins)
    sources = []
    for folder in [primary, *comparisons]:
        info, _, other_wins = load_panel(folder)
        assert info["evaluation_seed"] == seed
        other_wins = other_wins.intersection(rows)
        sources.append(dict(folder=str(folder.resolve()), checkpoint_step=info["training_steps"],
                            episodes=info["episodes"], wins_on_primary_panel=len(other_wins),
                            wins_on_primary_losses=sorted(losses & other_wins)))
        union.update(other_wins)

    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", False)
    solid = np.append(np.asarray(SOLID_BLOCKS), BlockType.LAVA.value)

    @jax.jit
    @jax.vmap
    def reset(eval_seed, episode):
        key = jax.random.split(jax.random.fold_in(jax.random.PRNGKey(eval_seed), episode), 2)[0]
        _, state = env.reset(key, env.default_params)
        inventory = state.inventory
        starting_items = (inventory.wood, inventory.stone, inventory.wood_pickaxe,
                          inventory.stone_pickaxe, inventory.iron_pickaxe)
        return key, state.map, state.player_position, starting_items

    def regenerate(panel_seed, ids):
        keys, maps, positions, starting_items = jax.device_get(reset(
            np.full(len(ids), panel_seed, dtype=np.uint32), np.asarray(ids, dtype=np.int32)))
        assert not any(np.any(item) for item in starting_items), "Proof assumes empty starting tools and materials"
        for i, key, tiles, position in zip(ids, keys, maps, positions):
            yield dict(episode=int(i), reset_key=key.tolist(), **inspect_spawn(tiles, position, solid))

    known, = regenerate(27112689, [652])
    assert known["reset_key"] == [3505653215, 2431255563]
    assert known["sealed_without_wood"] and known["safe_tiles"] == 93
    audits = []
    for start in range(0, count, 128):
        for row in regenerate(seed, range(start, min(start + 128, count))):
            i = row["episode"]
            if i in losses or row["no_starting_tree"]:
                episode = rows[i]
                row.update(primary_won=i in wins, won_by_any=i in union, length=int(episode["length"]),
                           collected_wood=parse_flag(episode["collect_wood"]),
                           timeout=parse_flag(episode["timeout"]))
                audits.append(row)
    impossible = {r["episode"] for r in audits if r["sealed_without_wood"]}
    assert not impossible & union, "A solved world cannot be certified impossible"
    assert all(not r["collected_wood"] for r in audits if r["episode"] in impossible)
    unresolved = set(rows) - union - impossible
    result = dict(craftax_version=version("craftax"), backend=jax.default_backend(),
                  seed=seed, worlds=count, primary_wins=len(wins), primary_losses=len(losses),
                  no_starting_tree=sum(r["no_starting_tree"] for r in audits),
                  impossible_episodes=sorted(impossible), known_solvable_by_policy_union=len(union),
                  unresolved_episodes=sorted(unresolved), ceiling_lower_wins=len(union),
                  ceiling_upper_wins=count-len(impossible), sources=sources,
                  positive_control=known, loss_and_no_tree_audit=audits)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print({k:v for k,v in result.items() if k not in ("loss_and_no_tree_audit","sources","positive_control")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("comparisons", type=Path, nargs="*")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args.primary, args.comparisons, args.out)
