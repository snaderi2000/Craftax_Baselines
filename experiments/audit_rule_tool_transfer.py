"""Test frozen replay-trained edit models under matched tool interventions."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from craftax.craftax_classic.constants import Action
from experiments.compare_observable_world_models import OUTPUT, load_fits
from experiments.prerequisite_encounters import CHUNK_SIZE, INVENTORY_FIELDS, OFFSETS, _environment, _reset
from experiments.run_active_mining_trials import menus
from models.observable_prerequisite_filter import PrerequisiteFilter


@jax.jit
def stationary_rows(base, key, inventories):
    env = _environment()

    def one(counts):
        state = base.replace(inventory=base.inventory.replace(**dict(zip(INVENTORY_FIELDS, counts))))
        before = env.get_obs(state)
        after, successor, _, done, _ = env.step(key, state, Action.DO.value, env.default_params)
        valid = (~done & (successor.player_position == state.player_position).all()
                 & (successor.player_direction == state.player_direction))
        return before, after, valid

    return jax.vmap(one)(inventories)


def decode(obs):
    view = obs[:, :1323].reshape(-1, 7, 9, 21)
    terrain = view[..., :17].argmax(axis=-1)
    ahead = np.asarray(OFFSETS)[obs[:, 1339:1343].argmax(axis=1)]
    right = np.column_stack((ahead[:, 1], -ahead[:, 0]))
    positions = np.stack((ahead, right, -ahead, -right), axis=1) + [3, 4]
    n = np.arange(len(obs))
    local = terrain[n[:, None], positions[..., 0], positions[..., 1]]
    inv = np.rint(obs[:, 1323:1335] * 10).astype(np.int32)
    vitals = np.rint(obs[:, 1335:1339] * 10)
    status = np.column_stack((vitals, np.minimum(9, np.floor(10 * obs[:, 1343])),
                              obs[:, 1344])).astype(np.int32)
    front_mob = view[n, positions[:, 0, 0], positions[:, 0, 1], 17:].any(axis=1)
    return inv, local, status, front_mob


def cases(seed, tile, inventories):
    state, facing_cell, step_key = _reset(seed)
    state = state.replace(map=state.map.at[tuple(facing_cell)].set(tile))
    results = []
    for first in range(0, len(inventories), CHUNK_SIZE):
        chunk = inventories[first:first + CHUNK_SIZE]
        padded = np.pad(chunk, ((0, CHUNK_SIZE - len(chunk)), (0, 0)), mode="edge")
        raw = stationary_rows(state, step_key, jnp.asarray(padded))
        results.append(tuple(np.asarray(field)[:len(chunk)] for field in raw))
    before, after, valid = (np.concatenate(fields) for fields in zip(*results))
    inv, local, status, has_mob = decode(before)
    next_inv, next_local, _, _ = decode(after)
    if (not valid.all() or has_mob.any() or not (status[:, :4] == 9).all()
            or status[:, 5].any() or not np.array_equal(inventories, inv) or not (local[:, 0] == tile).all()):
        raise ValueError("Pre-action matched encounter or registration checks failed")
    return inv, local, status, next_inv, next_local


def summarize(predicted, actual, current, selected, resource_slot, tile_after):
    p, a, c = predicted[selected], actual[selected], current[selected]

    def pair_counts(array):
        pair = array[:, [resource_slot, 12]]
        before = c[:, [resource_slot, 12]]
        gain = (pair[:, 0] == before[:, 0] + 1) & (pair[:, 1] == tile_after)
        copy = (pair == before).all(axis=1)
        return dict(joint_gain_and_conversion=int(gain.sum()), joint_copy=int(copy.sum()),
                    partial_or_other=int((~(copy | gain)).sum()))

    return dict(rows=len(a), observed=pair_counts(a), predicted=pair_counts(p),
                joint_exact=int((p[:, [resource_slot, 12]] == a[:, [resource_slot, 12]]).all(1).sum()),
                all_16_fields_exact=int((p == a).all(1).sum()),
                resource_exact=int((p[:, resource_slot] == a[:, resource_slot]).sum()),
                front_exact=int((p[:, 12] == a[:, 12]).sum()))


def compare(task, models, prereqs, seeds):
    start = np.array(task["initial_inventory"])
    inventories = menus(start)
    tool = int(np.asarray(task["confirmed_guard"]).item())
    resource = int(np.flatnonzero(np.array(task["effect_inventory_delta"]) > 0).item())
    material, after = task["front"], task["effect_front_after"]
    rows = [cases(s, material, inventories) for s in seeds]
    inv, tiles, status, next_inv, next_tiles = (np.concatenate(values) for values in zip(*rows))
    actions = np.full(len(inv), task["action"])
    if task["action"] != Action.DO.value or (inv[:, resource] != 0).any():
        raise ValueError("Fixture must match the demonstrated action and leave inventory capacity free")
    actual, current = np.column_stack((next_inv, next_tiles)), np.column_stack((inv, tiles))
    mask = inv[:, tool] > 0
    output = dict(tool_slot=tool, resource_slot=resource, front_id=material, rows=len(inv),
                  archived_demo_slots=np.flatnonzero(start).tolist(), masks_per_seed=len(inventories))
    # Archive masks are in binary order; toggling only the tool preserves the
    # relative order of all other bits. The same reset and step key stay fixed.
    other = np.arange(inv.shape[1]) != tool
    if not np.array_equal(inv[mask][:, other], inv[~mask][:, other]):
        raise ValueError("Tool on/off rows are not paired")
    if not np.array_equal(tiles[mask], tiles[~mask]) or not np.array_equal(status[mask], status[~mask]):
        raise ValueError("World context differs between paired trials")
    v1 = models["v1"].predict(actions, inv, tiles)
    v2 = models["v2"].predict(actions, inv, tiles, status=status)
    guarded = prereqs.apply(actions, inv, tiles, *v2)
    for name, pred_tuple in (("v1", v1), ("v2", v2), ("v2_prerequisites", guarded)):
        pred = np.column_stack(pred_tuple)
        pair = [resource, 12]
        correct = (pred[:, pair] == actual[:, pair]).all(axis=1)
        output[name] = dict(
            tool_present=summarize(pred, actual, current, mask, resource, after),
            tool_absent=summarize(pred, actual, current, ~mask, resource, after),
            matched_pairs=len(inv) // 2,
            correct_on_both=int((correct[mask] & correct[~mask]).sum()),
            changed_prediction_when_toggling_tool=int((pred[mask][:, pair] != pred[~mask][:, pair]).any(1).sum()),
        )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=OUTPUT)
    args = parser.parse_args()
    directory = args.run / "models"
    models = load_fits(directory, "all")
    prereqs = PrerequisiteFilter.from_dict(json.loads((directory / "all_prerequisites.json").read_text()))
    prior = ROOT / "concept_mapping/runs/active_mining_prerequisites_v1/results.json"
    tasks = json.loads(prior.read_text())["tasks"]
    seeds = list(range(58140, 58148))
    with jax.default_device(jax.devices("cpu")[0]):
        result = {name: compare(task, models, prereqs, seeds) for name, task in tasks.items()}
    report = dict(
        seeds=seeds, prior_experiment=str(prior.relative_to(ROOT)),
        fitted_program_sha256={name: hashlib.sha256((directory / f"all_{name}.json").read_bytes()).hexdigest()
                               for name in ("v1", "v2", "prerequisites")},
        setting="Matched stationary DO, awake and healthy with room for target resource. Every binary subset "
                "of the positive demo's occupied inventory slots; others zero. Non-target tiles are observed. "
                "Compare predicted joint resource count and front tile, then check all 16 output fields.",
        prior_context="Only the v2_prerequisites candidate incorporates the separately identified "
                      "necessary guards. This is transfer to fresh maps in a familiar intervention design.",
        tasks=result,
    )
    (args.run / "controlled_tool_transfer.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, panel in result.items():
        for model in ("v1", "v2", "v2_prerequisites"):
            print(name, model, "both exact", panel[model]["correct_on_both"], "/", panel[model]["matched_pairs"])


if __name__ == "__main__":
    main()
