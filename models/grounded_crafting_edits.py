"""Apply experimentally grounded joint crafting edits to public inventory forecasts."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations
import json
from operator import index

import numpy as np

from models.offline_transition_rules import _integers


@dataclass(frozen=True)
class CraftBinding:
    action: int
    target: int
    costs: tuple[int, ...]
    landmarks: tuple[int, ...]
    delta: tuple[int, ...]


def _binding(slot, record):
    """Accept consistent single-product acquisitions with recorded contrasts."""
    action = index(record["action"])
    costs = tuple(map(index, record["costs"]))
    stations = tuple(sorted(set(map(index, record["landmarks"]))))
    evidence = record["evidence"]
    positives = evidence["archive_positives"]
    if not positives or not 0 <= slot < len(costs) or not stations:
        return None
    delta = tuple(map(index, positives[0]["delta"]))
    if len(delta) != len(costs) or [i for i, v in enumerate(delta) if v > 0] != [slot]:
        return None
    if costs != tuple(max(-v, 0) for v in delta):
        return None
    if any(row["action"] != action or tuple(row["delta"]) != delta
           or not set(stations).issubset(row["ring"]) for row in positives):
        return None
    required = {i for i, cost in enumerate(costs) if cost}
    omissions = evidence["ingredient_omission_probes"]
    if {row["removed_one_from_slot"] for row in omissions} != required or any(
            row["gained_tool"] for row in omissions):
        return None
    station_set = frozenset(stations)
    probes = evidence["landmark_probes"]
    tested = {frozenset(row["tile_ids"]) for row in probes}
    # Require actual contrasts for each subset of just these landmarks.
    if not all(frozenset(group) in tested for n in range(len(stations) + 1)
               for group in combinations(stations, n)):
        return None
    if any(row["joint_effect"] != station_set.issubset(row["tile_ids"]) for row in probes):
        return None
    return CraftBinding(action, slot, costs, stations, delta)


class CraftingEdits:
    def __init__(self, recipes, source_payload_sha256, source_sha256=None):
        self.recipes = tuple(sorted(recipes, key=lambda r: r.action))
        if len({r.action for r in self.recipes}) != len(self.recipes):
            raise ValueError("Expected one grounded inventory effect per crafting action")
        if len({len(r.costs) for r in self.recipes}) > 1:
            raise ValueError("Recipe inventory layouts differ")
        self.source_payload_sha256 = source_payload_sha256
        self.source_sha256 = source_sha256

    @classmethod
    def from_experiment(cls, payload, *, source_sha256=None):
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        recipes = []
        for slot, record in payload["crafting"].items():
            rule = _binding(int(slot), record)
            if rule is not None:
                recipes.append(rule)
        return cls(recipes, sha256(canonical).hexdigest(), source_sha256)

    def apply(self, actions, inventory, ring, status, proposed_inventory):
        """Only awake agents missing the product are within the supported domain."""
        actions = _integers(actions, 1, "actions")
        inv = _integers(inventory, 2, "inventory")
        ring = _integers(ring, 2, "ring")
        status = _integers(status, 2, "status")
        prediction = _integers(proposed_inventory, 2, "proposed_inventory").copy()
        if (prediction.shape != inv.shape or len(actions) != len(inv) or
                ring.shape != (len(inv), 8) or len(status) != len(inv) or status.shape[1] < 6):
            raise ValueError("Expected aligned actions, inventory, 8 adjacent tiles and observed status")
        for rule in self.recipes:
            if inv.shape[1] != len(rule.costs):
                raise ValueError("Inventory width differs from fitted crafting effects")
            rows = (actions == rule.action) & (status[:, 5] == 0) & (inv[:, rule.target] == 0)
            if not rows.any():
                continue
            applicable = (inv[rows] >= rule.costs).all(axis=1)
            for tile in rule.landmarks:
                applicable &= (ring[rows] == tile).any(axis=1)
            for col, delta in enumerate(rule.delta):
                if delta:
                    prediction[rows, col] = inv[rows, col] + applicable * delta
        return prediction

    def to_dict(self):
        return {"format": "grounded_crafting_edits_v1", "source_sha256": self.source_sha256,
                "source_payload_sha256": self.source_payload_sha256,
                "recipes": [asdict(r) for r in self.recipes]}

    @classmethod
    def from_dict(cls, payload):
        if payload["format"] != "grounded_crafting_edits_v1":
            raise ValueError("Unknown crafting model format")
        recipes = [CraftBinding(index(r["action"]), index(r["target"]), tuple(r["costs"]),
                                tuple(r["landmarks"]), tuple(r["delta"])) for r in payload["recipes"]]
        return cls(recipes, payload["source_payload_sha256"], payload.get("source_sha256"))
