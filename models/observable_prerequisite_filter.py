"""Apply experimentally identified necessary conditions to a frozen edit model.

Each binding concerns a recorded action, facing tile, and specific edit values.
An absent required item can veto that proposed edit. The filter never proposes
an edit itself. Terrain column zero must be the original facing cell.
"""

from dataclasses import asdict, dataclass
from operator import index

import numpy as np

from models.offline_transition_rules import _inputs, _integers


@dataclass(frozen=True)
class Binding:
    action: int
    front: int
    required_slots: tuple[int, ...]
    inventory_delta: tuple[int, ...]
    front_after: int


class PrerequisiteFilter:
    def __init__(self, bindings, source_sha256=None, base_sha256=None):
        self.bindings = tuple(sorted(bindings, key=lambda b: (b.action, b.front)))
        self.source_sha256 = source_sha256
        self.base_sha256 = base_sha256
        widths = {len(b.inventory_delta) for b in self.bindings}
        if len(widths) > 1 or 0 in widths:
            raise ValueError("All bindings must use the same nonempty inventory layout")
        keys = [(b.action, b.front) for b in self.bindings]
        if len(keys) != len(set(keys)):
            raise ValueError("Expected one confirmed joint-effect guard per action and front tile")
        for binding in self.bindings:
            if any(slot < 0 or slot >= len(binding.inventory_delta) for slot in binding.required_slots):
                raise ValueError("Guard references a slot outside its inventory layout")

    @classmethod
    def from_experiment(cls, payload, *, source_sha256=None, base_sha256=None):
        """Import only confirmed nonempty prerequisites found by the controlled experiment."""
        bindings = []
        for task in payload["tasks"].values():
            required = task["confirmed_guard"]
            if not required:
                continue
            bindings.append(Binding(index(task["action"]), index(task["front"]),
                                    tuple(sorted(set(map(index, required)))),
                                    tuple(map(index, task["effect_inventory_delta"])),
                                    index(task["effect_front_after"])))
        return cls(bindings, source_sha256, base_sha256)

    def apply(self, actions, inventory, tiles, proposed_inventory, proposed_tiles):
        actions, inv, tiles = _inputs(actions, inventory, tiles)
        proposed_inventory = _integers(proposed_inventory, 2, "proposed_inventory")
        proposed_tiles = _integers(proposed_tiles, 2, "proposed_tiles")
        if not tiles.shape[1] or inv.shape != proposed_inventory.shape or tiles.shape != proposed_tiles.shape:
            raise ValueError("Proposals must align with all fields and include the facing terrain column")
        if self.bindings and inv.shape[1] != len(self.bindings[0].inventory_delta):
            raise ValueError("Observation inventory width differs from the learned bindings")
        out_inv, out_tiles = proposed_inventory.copy(), proposed_tiles.copy()
        for binding in self.bindings:
            absent = (inv[:, binding.required_slots] <= 0).any(axis=1)
            veto = (actions == binding.action) & (tiles[:, 0] == binding.front) & absent
            for slot, delta in enumerate(binding.inventory_delta):
                if delta:
                    mask = veto & (proposed_inventory[:, slot] - inv[:, slot] == delta)
                    out_inv[mask, slot] = inv[mask, slot]
            mask = veto & (proposed_tiles[:, 0] == binding.front_after)
            out_tiles[mask, 0] = tiles[mask, 0]
        return out_inv, out_tiles

    def to_dict(self):
        return {"format": "confirmed_prerequisite_filter_v1",
                "source_sha256": self.source_sha256, "base_sha256": self.base_sha256,
                "bindings": [asdict(b) for b in self.bindings]}

    @classmethod
    def from_dict(cls, payload):
        if payload["format"] != "confirmed_prerequisite_filter_v1":
            raise ValueError("Unknown prerequisite filter format")
        bindings = [Binding(index(b["action"]), index(b["front"]), tuple(map(index, b["required_slots"])),
                            tuple(map(index, b["inventory_delta"])), index(b["front_after"]))
                    for b in payload["bindings"]]
        return cls(bindings, payload.get("source_sha256"), payload.get("base_sha256"))
