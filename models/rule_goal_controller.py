"""Choose primitive actions that could produce an observed inventory effect.

The controller receives grounded rules, an inventory goal and movement controls.
It registers public terrain views with observed odometry and plans through seen
traversable terrain. No simulator state, station names or tool IDs are used.
"""

from collections import deque
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ActionRule:
    action: int
    gain_slot: int
    near_tiles: tuple = ()
    front_tile: int | None = None
    required_items: tuple = ()


def offset(position, direction):
    return position[0] + direction[0], position[1] + direction[1]


class RuleGoalController:
    """One episode. Call next_action on reset and on each real successor."""

    def __init__(self, target_slot, mining_rules, recipes, move_actions, *,
                 try_recipes_on_failure=False):
        self.target_slot = target_slot
        self.recipes = tuple(recipes)
        self.rules = tuple(mining_rules) + self.recipes
        self.moves = dict(move_actions)
        if set(self.moves) != {(-1, 0), (1, 0), (0, -1), (0, 1)}:
            raise ValueError("Expected four cardinal direction-to-action entries")
        self.try_recipes_on_failure = try_recipes_on_failure
        self.position = (0, 0)
        self.terrain = {}
        self.walkable = set()
        self.blocked = set()
        self.pending_move = None
        self.pending_rule = None
        self.failed = set()
        self.failure_count = 0
        self.initial_count = None
        self.intent = "awaiting first observation"
        self.last_rule = None

    def _observe(self, view, inv, displacement):
        self.position = offset(self.position, displacement)
        if self.pending_move is not None and displacement == (0, 0):
            self.blocked.add(self.pending_move)
        self.pending_move = None
        if self.pending_rule is not None:
            rule, before = self.pending_rule
            if inv[rule.gain_slot] <= before[rule.gain_slot]:
                # The same grounded operator input just failed. Retrying it
                # from another angle with identical inventory adds no evidence
                # in the staged stationary task. New gear permits a new try.
                self.failed.add((rule, before))
                self.failure_count += 1
            self.pending_rule = None
        height, width = view.shape
        cy, cx = height // 2, width // 2
        self.radius = (cy, cx)
        py, px = self.position
        for y, x in np.ndindex(view.shape):
            self.terrain[(py + y - cy, px + x - cx)] = int(view[y, x])
        self.walkable.add(int(view[cy, cx]))
        self.blocked.discard(self.position)

    def _reachable(self):
        """Map floor locations to (distance, first primitive move direction)."""
        result = {self.position: (0, None)}
        queue = deque([self.position])
        while queue:
            position = queue.popleft()
            distance, first = result[position]
            for direction in self.moves:
                dest = offset(position, direction)
                if (dest not in result and dest not in self.blocked
                        and self.terrain.get(dest) in self.walkable):
                    result[dest] = (distance + 1, first or direction)
                    queue.append(dest)
        return result

    def _stance(self, rule, position, facing):
        if rule.near_tiles:
            nearby = {self.terrain.get(offset(position, (dy, dx)))
                      for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx}
            if not all(tile in nearby for tile in rule.near_tiles):
                return False, None
        if rule.front_tile is None:
            return True, None
        for direction in (facing, *(d for d in self.moves if d != facing)):
            if self.terrain.get(offset(position, direction)) == rule.front_tile:
                return True, direction
        return False, None

    def _toward_frontier(self, rule, reachable):
        """Reveal more observed floor on the way to an already seen landmark."""
        tile_ids = set(rule.near_tiles)
        if rule.front_tile is not None:
            tile_ids.add(rule.front_tile)
        anchors = [p for p, tile in self.terrain.items() if tile in tile_ids]
        if not anchors:
            return None
        ry, rx = self.radius
        candidates = []
        for (y, x), (dist, first) in reachable.items():
            if first is None:
                continue
            unseen = any((yy, xx) not in self.terrain for yy in range(y-ry, y+ry+1)
                         for xx in range(x-rx, x+rx+1))
            if unseen:
                remaining = min(abs(y-ay) + abs(x-ax) for ay, ax in anchors)
                candidates.append((dist + remaining, remaining, dist, first))
        return min(candidates)[-1] if candidates else None

    def _step_for(self, rule, reachable, inv, facing):
        stances = []
        for position, (distance, first) in reachable.items():
            valid, turn = self._stance(rule, position, facing)
            if valid:
                stances.append((distance, position, first, turn))
        if stances:
            _, _, direction, turn = min(stances)
            if direction is None and (turn is None or turn == facing):
                self.pending_rule = (rule, inv)
                self.intent = f"apply operator for slot {rule.gain_slot}"
                return rule.action
            if direction is None:
                direction = turn
        else:
            direction = self._toward_frontier(rule, reachable)
            if direction is None:
                return None
        self.pending_move = offset(self.position, direction)
        self.intent = f"navigate for slot {rule.gain_slot}"
        return self.moves[direction]

    def _producers(self, slot, inv, visiting):
        """Regress requested gains through prerequisites, avoiding cycles."""
        if slot in visiting:
            return
        for rule in self.rules:
            if rule.gain_slot != slot:
                continue
            if (rule, inv) in self.failed:
                if self.try_recipes_on_failure and not rule.required_items and rule.front_tile is not None:
                    for recipe in self.recipes:
                        if (not inv[recipe.gain_slot] and (recipe, inv) not in self.failed
                                and all(inv[k] >= n for k, n in recipe.required_items)):
                            yield recipe
                continue
            missing = [k for k, n in rule.required_items if inv[k] < n]
            if missing:
                for k in missing:
                    yield from self._producers(k, inv, visiting | {slot})
            else:
                yield rule

    def next_action(self, terrain, inventory, facing, displacement=(0, 0)):
        inv = tuple(map(int, inventory))
        facing = tuple(map(int, facing))
        self._observe(np.asarray(terrain), inv, tuple(map(int, displacement)))
        self.last_rule = None
        if self.initial_count is None:
            self.initial_count = inv[self.target_slot]
        if inv[self.target_slot] > self.initial_count:
            self.intent = "goal reached"
            return None
        reachable = self._reachable()
        for rule in self._producers(self.target_slot, inv, set()):
            action = self._step_for(rule, reachable, inv, facing)
            if action is not None:
                self.last_rule = rule
                return action
        self.intent = "no supported action"
        return None
