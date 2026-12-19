"""Predict the local effects of a chosen action from a public Classic observation."""
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.offline_transition_data import FACINGS, _decode_one_hot
from experiments.world_model_replay_panels import status_from_observations
from models.grounded_crafting_edits import CraftingEdits
from models.observable_edit_rules import ObservableEditModel
from models.observable_prerequisite_filter import PrerequisiteFilter


class LocalSymbolicWorldModel:
    def __init__(self, passive, prerequisites, crafting):
        self.passive = passive
        self.prerequisites = prerequisites
        self.crafting = crafting

    @classmethod
    def load(cls, model_directory):
        root = Path(model_directory)
        base = (root / "all_v2.json").read_bytes()
        requirements = (root / "all_prerequisites.json").read_bytes()
        mining = json.loads(requirements)
        recipes = json.loads((root / "all_crafting.json").read_text())
        digest = hashlib.sha256(base).hexdigest()
        if (mining["base_sha256"] != digest or recipes["base_sha256"] != digest or
                recipes["mining_prerequisites_sha256"] != hashlib.sha256(requirements).hexdigest()):
            raise ValueError("The serialized components refer to different model versions")
        return cls(ObservableEditModel.from_dict(json.loads(base)),
                   PrerequisiteFilter.from_dict(mining), CraftingEdits.from_dict(recipes))

    def predict(self, observations, actions):
        """Return (next inventory, next terrain at the current four neighboring cells).

        Accept a single flat observation and scalar action, or a batch of each.
        The four output tile IDs are ordered ahead, right, back, left in the
        input frame. They stay attached to those physical locations after a move.
        """
        obs, act = np.asarray(observations), np.asarray(actions)
        single = obs.ndim == 1 and act.ndim == 0
        if single:
            obs, act = obs[None, :], act[None]
        if (obs.ndim != 2 or obs.shape[1] < 1345 or act.shape != (len(obs),) or
                act.dtype.kind not in "iu" or np.any((act < 0) | (act > 16))):
            raise ValueError("Expected a public Classic observation and an integer action ID per row")
        view = obs[:, :1323].reshape(-1, 7, 9, 21)
        dy = np.array([-1,-1,-1,0,1,1,1,0])
        dx = np.array([-1,0,1,1,1,0,-1,-1])
        ring = _decode_one_hot(view[:,3+dy,4+dx,:17], "adjacent terrain")
        facing = FACINGS[_decode_one_hot(obs[:,1339:1343], "facing")]
        right = np.column_stack((facing[:,1], -facing[:,0]))
        offsets = np.stack((facing, right, -facing, -right), axis=1)
        rows = np.arange(len(obs))[:,None]
        terrain = _decode_one_hot(view[rows,3+offsets[:,:,0],4+offsets[:,:,1],:17], "terrain")
        scaled = obs[:,1323:1335].astype(np.float64) * 10
        if not np.isfinite(scaled).all() or (abs(scaled - np.rint(scaled)) > 0.05).any():
            raise ValueError("Inventory observations must represent integer counts")
        inv = np.rint(scaled).astype(np.int32)
        status = status_from_observations(obs)
        proposed = self.passive.predict(act, inv, terrain, status=status)
        next_inv, next_tiles = self.prerequisites.apply(act, inv, terrain, *proposed)
        next_inv = self.crafting.apply(act, inv, ring, status, next_inv)
        return (next_inv[0], next_tiles[0]) if single else (next_inv, next_tiles)
