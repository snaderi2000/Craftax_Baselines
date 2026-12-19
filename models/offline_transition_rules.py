"""Induce executable action-conditioned edit lists from integer transitions.

Each rule changes one coordinate. All predicates read the state at t. For each
coordinate the first matching rule that makes a change wins; otherwise copy.
Anonymous IDs have no predefined effects or prerequisites.
"""

from dataclasses import asdict, dataclass
from itertools import combinations

import numpy as np


TILE_NAMES = ("ahead", "right", "back", "left")


def _integers(array, ndim, name):
    array = np.asarray(array)
    if array.ndim != ndim or not np.issubdtype(array.dtype, np.integer):
        raise ValueError(f"{name} must be an {ndim}-dimensional integer array")
    # Signed values are needed for inventory differences.
    return array.astype(np.int64, copy=False)


def _inputs(actions, inventory, tiles):
    actions = _integers(actions, 1, "actions")
    inventory = _integers(inventory, 2, "inventory")
    tiles = _integers(tiles, 2, "tiles")
    if not (len(actions) == len(inventory) == len(tiles)):
        raise ValueError("actions, inventory and tiles must have one common row count")
    return actions, inventory, tiles


def _bits(mask):
    return int.from_bytes(np.packbits(mask, bitorder="little").tobytes(), "little")


@dataclass(frozen=True)
class Guard:
    op: str
    column: int | None
    value: int

    def test(self, actions, inventory, tiles):
        if self.op == "action_is":
            return actions == self.value
        if self.op == "tile_is":
            return tiles[:, self.column] == self.value
        if self.op == "count_ge":
            return inventory[:, self.column] >= self.value
        raise ValueError(f"unknown predicate {self.op}")


@dataclass(frozen=True)
class Rule:
    guards: tuple[Guard, ...]
    op: str
    target: int
    value: int
    train_correct_edits: int
    train_wrong_edits: int

    def to_dict(self):
        fields = asdict(self)
        fields["guards"] = [asdict(g) for g in self.guards]
        return fields


def _conditions(inventory, tiles, max_conditions):
    """All distinct training-row masks, shortest conjunction first, for one action."""
    full = (1 << len(inventory)) - 1
    candidates = [((), full)]
    if max_conditions == 1:
        return candidates
    # Ignore non-informative or equivalent columns within this action slice.
    # Where predicates are observationally equivalent the first representative
    # wins: tile then inventory, ascending column, then ascending observed value.
    seen = {0, full}
    singles = []
    for op, array in (("tile_is", tiles), ("count_ge", inventory)):
        for col in range(array.shape[1]):
            feature = array[:, col]
            for value in np.unique(feature):
                match = feature == value if op == "tile_is" else feature >= value
                mask = _bits(match)
                if mask not in seen:
                    seen.add(mask)
                    singles.append((Guard(op, col, int(value)), mask))
    candidates.extend(((literal,), mask) for literal, mask in singles)
    if max_conditions == 3:
        for (first, a), (second, b) in combinations(singles, 2):
            mask = a & b
            if mask not in seen:
                seen.add(mask)
                candidates.append(((first, second), mask))
    return candidates


def _fit_target(action, candidates, current, following, op, col):
    """Greedily add the highest positive score rule for one action/output."""
    edits = following != current
    if not np.any(edits):
        return []
    values = following - current if op == "add" else following
    effects = []
    for value in np.unique(values[edits]):
        right = _bits(edits & (values == value))
        # A tile already equal to a proposed value is an inert SET and passes
        # through to later rules. Every nonzero inventory ADD is active.
        active = (1 << len(current)) - 1 if op == "add" else _bits(current != value)
        effects.append((int(value), right, active))

    remaining = (1 << len(current)) - 1
    action_guard = Guard("action_is", None, int(action))
    learned = []
    while remaining:
        best = None
        best_rank = None
        for value, right, active in effects:
            eligible = remaining & active
            positives = eligible & right
            if not positives:
                continue
            negatives = eligible & ~right
            for guards, mask in candidates:
                correct = (positives & mask).bit_count()
                if not correct:
                    continue
                wrong = (negatives & mask).bit_count()
                # This conservative loss charges every false edit, even if
                # copying was also wrong. One literal costs half an edit.
                n_literals = 1 + len(guards)
                score_twice = 2 * (correct - wrong) - n_literals
                if score_twice <= 0:
                    continue
                rank = (score_twice, -wrong, -n_literals, correct)
                if best_rank is None or rank > best_rank:
                    best_rank = rank
                    best = (guards, value, correct, wrong, eligible & mask)
        if best is None:
            break
        guards, value, correct, wrong, covered = best
        rule = Rule((action_guard, *guards), op, col, value, correct, wrong)
        learned.append(rule)
        remaining &= ~covered
    return learned


class GuardedEditModel:
    def __init__(self, rules, inventory_size, tile_size, max_conditions=3):
        self.rules = list(rules)
        self.inventory_size = inventory_size
        self.tile_size = tile_size
        self.max_conditions = max_conditions

    @classmethod
    def fit(cls, actions, inventory, tiles, next_inventory, next_tiles, *, max_conditions=3):
        """Fit on training rows only. IDs, thresholds, effects and ties use them alone."""
        if max_conditions not in (1, 2, 3):
            raise ValueError("max_conditions must be 1, 2 or 3 including the action guard")
        actions, inventory, tiles = _inputs(actions, inventory, tiles)
        next_inventory = _integers(next_inventory, 2, "next_inventory")
        next_tiles = _integers(next_tiles, 2, "next_tiles")
        if next_inventory.shape != inventory.shape or next_tiles.shape != tiles.shape:
            raise ValueError("source and target arrays must agree on field counts and rows")
        rules = []
        for action in np.unique(actions):
            selection = actions == action
            inv, local = inventory[selection], tiles[selection]
            after_inv, after_local = next_inventory[selection], next_tiles[selection]
            if np.array_equal(inv, after_inv) and np.array_equal(local, after_local):
                continue
            candidates = _conditions(inv, local, max_conditions)
            for op, before, after in (("add", inv, after_inv), ("set", local, after_local)):
                for col in range(before.shape[1]):
                    rules.extend(
                        _fit_target(action, candidates, before[:, col], after[:, col], op, col)
                    )
        return cls(rules, inventory.shape[1], tiles.shape[1], max_conditions)

    def predict(self, actions, inventory, tiles):
        actions, inventory, tiles = _inputs(actions, inventory, tiles)
        if inventory.shape[1] != self.inventory_size or tiles.shape[1] != self.tile_size:
            raise ValueError("input field counts must match the training data")
        inv_pred, tile_pred = inventory.copy(), tiles.copy()
        available = {}
        for rule in self.rules:
            key = (rule.op, rule.target)
            if key not in available:
                available[key] = np.ones(len(actions), dtype=bool)
            match = available[key].copy()
            for guard in rule.guards:
                match &= guard.test(actions, inventory, tiles)
            if rule.op == "add":
                inv_pred[match, rule.target] += rule.value
            elif rule.op == "set":
                match &= tiles[:, rule.target] != rule.value
                tile_pred[match, rule.target] = rule.value
            else:
                raise ValueError(f"unknown effect {rule.op}")
            available[key][match] = False
        return inv_pred, tile_pred

    def to_dict(self):
        templates = []
        template_ids = {}
        bindings = []
        for rule in self.rules:
            signature = (rule.op, tuple(g.op for g in rule.guards))
            if signature not in template_ids:
                template_ids[signature] = len(templates)
                templates.append({"op": rule.op, "guards": list(signature[1])})
            bindings.append({
                "template": template_ids[signature],
                "arguments": [[g.column, g.value] for g in rule.guards],
                "target": rule.target,
                "value": rule.value,
                "train_correct_edits": rule.train_correct_edits,
                "train_wrong_edits": rule.train_wrong_edits,
            })
        payload = {
            "format": "guarded_edits_v1",
            "inventory_size": self.inventory_size,
            "tile_size": self.tile_size,
            "tile_order": list(TILE_NAMES) if self.tile_size == len(TILE_NAMES) else None,
            "max_conditions": self.max_conditions,
            "selection": "maximize correct edits minus wrong edits minus 0.5 per literal",
            "semantics": "all guards read t; first non-inert match per field wins, else copy",
            "rules": [rule.to_dict() for rule in self.rules],
            "templates": templates,
            "bindings": bindings,
        }
        # Templates refer to exactly these observed bindings; they do not
        # license cross-products or other unseen instantiations.
        self.from_dict(payload)
        return payload

    @classmethod
    def from_dict(cls, payload):
        if payload["format"] != "guarded_edits_v1":
            raise ValueError("unknown rule file version")
        rules = []
        for binding in payload["bindings"]:
            template = payload["templates"][binding["template"]]
            guards = tuple(
                Guard(op, col, value)
                for op, (col, value) in zip(template["guards"], binding["arguments"], strict=True)
            )
            rules.append(Rule(guards, template["op"], binding["target"], binding["value"],
                              binding["train_correct_edits"], binding["train_wrong_edits"]))
        if "rules" in payload and [r.to_dict() for r in rules] != payload["rules"]:
            raise ValueError("template expansion disagrees with the recorded rules")
        return cls(rules, payload["inventory_size"], payload["tile_size"], payload["max_conditions"])
