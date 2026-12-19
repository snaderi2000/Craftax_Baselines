"""Learn anonymous guarded edits using public inventory, terrain and status.

All candidate thresholds and edits come from training. For each action, output
and residual effect, search every distinct one- and two-predicate mask. To
search triples, expand the 32 best pair masks by training edit F1. Inference
reads the pre-action state for every guard and copies unmodified fields.
"""

from heapq import nlargest
from itertools import combinations

import numpy as np

from models.offline_transition_rules import Guard, Rule, _bits, _inputs, _integers


PAIR_BEAM = 32


def _status_input(status, rows):
    status = _integers(status, 2, "status")
    if len(status) != rows:
        raise ValueError("Status needs one row per action")
    return status


def _literals(inv, tiles, status):
    full = (1 << len(inv)) - 1
    seen = {0, full}
    literals = []
    for kind, array in (("tile", tiles), ("count", inv), ("status", status)):
        for col, feature in enumerate(array.T):
            values = np.unique(feature)
            for x in values if kind == "tile" else values[1:]:
                if kind == "tile":
                    tests = [("tile_is", _bits(feature == x))]
                else:
                    ge = _bits(feature >= x)
                    tests = [(kind + "_lt", full ^ ge), (kind + "_ge", ge)]
                for op, mask in tests:
                    if mask not in seen:
                        seen.add(mask)
                        literals.append((Guard(op, col, int(x)), mask))
    return literals


def _candidates(literals, max_extra, full):
    """Masks deduplicated within the action, with shortest representative first."""
    masks = [((), full)]
    if max_extra == 0:
        return masks
    masks.extend(((i,), mask) for i, (_, mask) in enumerate(literals))
    if max_extra == 1:
        return masks
    seen = {mask for _, mask in masks}
    seen.add(0)
    for (i, (_, left)), (j, (_, right)) in combinations(enumerate(literals), 2):
        match = left & right
        if match not in seen:
            seen.add(match)
            masks.append(((i, j), match))
    return masks


def _best_guard(positive, negative, literals, masks, max_extra):
    """Score candidate masks on the still-eligible residual rows."""
    best_rank = (0,)
    best = None
    contenders = {}
    npos = positive.bit_count()

    def consider(indices, mask, correct, wrong):
        nonlocal best_rank, best
        length = len(indices) + 1  # Include the action predicate.
        gain = 2 * (correct - wrong) - length
        rank = (gain, -wrong, -length, correct)
        if gain > 0 and rank > best_rank:
            best_rank = rank
            best = (indices, mask, correct, wrong)

    for indices, mask in masks:
        hits = mask & positive
        correct = hits.bit_count()
        if not correct:
            continue
        errors = mask & negative
        wrong = errors.bit_count()
        consider(indices, mask, correct, wrong)
        if max_extra == 3 and len(indices) == 2 and wrong and 2 * correct - 4 >= best_rank[0]:
            # Group pairs with identical predictions on this residual task.
            # Expanding every literal from their representative gives identical
            # predictions here, even when their literal IDs differ.
            key = hits | errors
            if key not in contenders:
                f1 = 2 * correct / (npos + correct + wrong)
                contenders[key] = ((f1, correct - wrong, correct), indices, hits, errors)

    for _, indices, hits, errors in nlargest(PAIR_BEAM, contenders.values(), key=lambda c: c[0]):
        if 2 * hits.bit_count() - 4 < best_rank[0]:
            continue
        for k, (_, mask) in enumerate(literals):
            covered = hits & mask
            correct = covered.bit_count()
            if 2 * correct - 4 < best_rank[0]:
                continue
            false = errors & mask
            if false == errors:  # Adding a literal cannot improve the pair.
                continue
            consider((*indices, k), covered | false, correct, false.bit_count())
    return best_rank, best


def _target_rules(action, literals, masks, current, following, op, target, max_extra):
    changed = following != current
    values = following - current if op == "add" else following
    full = (1 << len(current)) - 1
    effects = [(int(v), _bits(changed & (values == v)),
                full if op == "add" else _bits(current != v)) for v in np.unique(values[changed])]
    remaining = full
    rules = []
    while remaining and effects:
        best_rank = (0,)
        best = None
        for value, right, active in effects:
            eligible = remaining & active
            positive = eligible & right
            if not positive:
                continue
            rank, candidate = _best_guard(positive, eligible & ~right, literals, masks, max_extra)
            if rank > best_rank:
                indices, mask, correct, wrong = candidate
                best_rank = rank
                best = (indices, value, correct, wrong, eligible & mask)
        if best is None:
            break
        indices, value, correct, wrong, covered = best
        guards = (Guard("action_is", None, int(action)), *(literals[i][0] for i in indices))
        rules.append(Rule(guards, op, target, value, correct, wrong))
        remaining &= ~covered
    return rules


def _test(guard, actions, inv, tiles, status):
    if guard.op == "count_lt":
        return inv[:, guard.column] < guard.value
    if guard.op == "status_lt":
        return status[:, guard.column] < guard.value
    if guard.op == "status_ge":
        return status[:, guard.column] >= guard.value
    return guard.test(actions, inv, tiles)


class ObservableEditModel:
    def __init__(self, rules, sizes, max_conditions):
        self.rules = list(rules)
        self.sizes = tuple(sizes)
        self.max_conditions = max_conditions

    @classmethod
    def fit(cls, actions, inventory, tiles, next_inventory, next_tiles, *, status, max_conditions=4):
        if max_conditions not in (1, 2, 3, 4):
            raise ValueError("max_conditions counts the action plus up to three context predicates")
        actions, inv, tiles = _inputs(actions, inventory, tiles)
        status = _status_input(status, len(actions))
        next_inventory = _integers(next_inventory, 2, "next_inventory")
        next_tiles = _integers(next_tiles, 2, "next_tiles")
        if inv.shape != next_inventory.shape or tiles.shape != next_tiles.shape:
            raise ValueError("Before and after fields must have equal shapes")
        rules = []
        for action in np.unique(actions):
            rows = actions == action
            now_inv, now_tiles = inv[rows], tiles[rows]
            after_inv, after_tiles = next_inventory[rows], next_tiles[rows]
            if np.array_equal(now_inv, after_inv) and np.array_equal(now_tiles, after_tiles):
                continue
            literals = _literals(now_inv, now_tiles, status[rows])
            masks = _candidates(literals, max_conditions - 1, (1 << len(now_inv)) - 1)
            for op, now, after in (("add", now_inv, after_inv), ("set", now_tiles, after_tiles)):
                for col in range(now.shape[1]):
                    rules.extend(_target_rules(action, literals, masks, now[:, col], after[:, col],
                                               op, col, max_conditions - 1))
        return cls(rules, (inv.shape[1], tiles.shape[1], status.shape[1]), max_conditions)

    def predict(self, actions, inventory, tiles, *, status):
        actions, inv, tiles = _inputs(actions, inventory, tiles)
        status = _status_input(status, len(actions))
        if self.sizes != (inv.shape[1], tiles.shape[1], status.shape[1]):
            raise ValueError("Inventory, tiles and status must match the fitted layout")
        inv_pred, tile_pred = inv.copy(), tiles.copy()
        available = {}
        for rule in self.rules:
            key = (rule.op, rule.target)
            if key not in available:
                available[key] = np.ones(len(actions), dtype=bool)
            match = available[key].copy()
            for guard in rule.guards:
                match &= _test(guard, actions, inv, tiles, status)
            if rule.op == "add":
                inv_pred[match, rule.target] += rule.value
            elif rule.op == "set":
                match &= tiles[:, rule.target] != rule.value
                tile_pred[match, rule.target] = rule.value
            else:
                raise ValueError(f"Unknown edit {rule.op}")
            available[key][match] = False
        return inv_pred, tile_pred

    def to_dict(self):
        return {"format": "observable_edits_v2", "sizes": list(self.sizes),
                "max_conditions": self.max_conditions, "pair_beam": PAIR_BEAM,
                "score": "correct edits minus wrong edits minus half a point per predicate",
                "semantics": "guards read t; first non-inert match per output wins, else copy",
                "rules": [rule.to_dict() for rule in self.rules]}

    @classmethod
    def from_dict(cls, payload):
        if payload["format"] != "observable_edits_v2":
            raise ValueError("Unknown model format")
        rules = []
        for record in payload["rules"]:
            fields = {**record, "guards": tuple(Guard(**g) for g in record["guards"])}
            rules.append(Rule(**fields))
        return cls(rules, payload["sizes"], payload["max_conditions"])
