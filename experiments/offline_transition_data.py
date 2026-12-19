"""Read a single recorded episode in Classic's local symbolic observation format."""
from dataclasses import dataclass

import numpy as np


# These offsets describe the public observation encoding, not action effects.
FACINGS = np.array([[0, -1], [0, 1], [-1, 0], [1, 0]])
SHIFTS = np.vstack(([0, 0], FACINGS))


@dataclass
class TransitionData:
    inventory: np.ndarray
    neighbors: np.ndarray
    actions: np.ndarray
    next_inventory: np.ndarray
    next_neighbors: np.ndarray
    steps: np.ndarray
    diagnostics: dict


def _decode_one_hot(values, name):
    if not (np.all((values == 0) | (values == 1)) and np.all(values.sum(-1) == 1)):
        raise ValueError(f"Malformed {name} one-hot encoding")
    return values.argmax(-1)


def load_transitions(path):
    """Register four terrain targets to the pre-action facing and physical cells.

    One file is one continuous trajectory. Its last action is skipped when there
    is no corresponding next observation. No episode joins or terminal resets
    are inferred. The learner only needs the first five returned arrays.
    """
    with np.load(path, allow_pickle=False) as trace:
        obs, actions = trace["obs"], trace["act"]
    if obs.ndim != 2 or len(obs) < 2 or obs.shape[1] < 1345:
        raise ValueError("Expected consecutive Classic local observations")
    n = len(obs) - 1
    if actions.ndim != 1 or len(actions) not in (n, n + 1):
        raise ValueError("Actions must index the pre-action observations")
    actions = actions[:n]
    if not np.issubdtype(actions.dtype, np.integer) or np.any((actions < 0) | (actions >= 17)):
        raise ValueError("Invalid recorded action ID")
    terrain = _decode_one_hot(obs[:, :1323].reshape(-1, 7, 9, 21)[..., :17], "terrain")
    scaled = obs[:, 1323:1335].astype(np.float64) * 10
    rounded = np.rint(scaled)
    if not np.all(np.isfinite(scaled)) or np.any(abs(scaled - rounded) > 0.05):
        raise ValueError("Inventory observations do not decode to integer counts")
    inventory = rounded.astype(np.int32)
    ahead = FACINGS[_decode_one_hot(obs[:-1, 1339:1343], "facing")]
    right = np.column_stack((ahead[:, 1], -ahead[:, 0]))
    offsets = np.stack((ahead, right, -ahead, -right), axis=1)
    cells = offsets + np.array([3, 4])
    steps = np.arange(n)
    neighbors = terrain[steps[:, None], cells[..., 0], cells[..., 1]]

    # Score every one-cell shift against exactly the same 35 interior cells.
    scores = np.column_stack([
        (terrain[:-1, 1:6, 1:8] == terrain[1:, 1-dy:6-dy, 1-dx:8-dx]).sum((1, 2))
        for dy, dx in SHIFTS
    ])
    best = scores == scores.max(1, keepdims=True)
    unique = best.sum(1) == 1
    if obs.shape[1] >= 1364:
        previous = _decode_one_hot(obs[1:, 1345:1362], "preceding action")
        if not np.array_equal(previous, actions):
            raise ValueError("Motion suffix disagrees with the recorded actions")
        dy_dx = obs[1:, 1362:1364][:, ::-1]
        matches = np.all(dy_dx[:, None] == SHIFTS, axis=2)
        if not matches.any(1).all():
            raise ValueError("Invalid observed displacement")
        selected = matches.argmax(1)
        source = "observed_motion_suffix"
    else:
        # Without odometry, omit ambiguous registrations and retain their source
        # indices through 'steps' so callers can still split by original time.
        selected = scores.argmax(1)
        steps = steps[unique]
        source = "unique_maximum_terrain_overlap"
    shift = SHIFTS[selected[steps]]
    destination = cells[steps] - shift[:, None, :]
    next_neighbors = terrain[steps[:, None] + 1, destination[..., 0], destination[..., 1]]
    diagnostics = {
        "observations": len(obs),
        "transitions": len(steps),
        "registration": source,
        "steps_with_unique_best_overlap": int(unique.sum()),
        "selected_shift_maximized_overlap": int(best[steps, selected[steps]].sum()),
        "aligned_matching_cells": int(scores[steps, selected[steps]].sum()),
        "unregistered_matching_cells": int(scores[steps, 0].sum()),
        "overlap_cells_checked": len(steps) * 35,
    }
    return TransitionData(inventory[steps], neighbors[steps], actions[steps], inventory[steps + 1],
                          next_neighbors, steps, diagnostics)
