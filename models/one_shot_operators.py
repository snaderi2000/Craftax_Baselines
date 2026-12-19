"""Online action-model induction for small, deterministic, stationary encounters.

The perceptual vocabulary is given. Item/tile IDs have no built-in meanings.
For each observed action and joint effect, keep short positive conjunctions
that agree with every example. Planning uses only unanimous predictions in
this restricted model class and only observed effects. No weights are fitted.
"""

from collections import defaultdict, deque
from dataclasses import dataclass
from itertools import combinations


@dataclass(frozen=True)
class Scene:
    front: int
    other_neighbors: tuple[int, ...]
    inventory: tuple[int, ...]

    def facts(self):
        facts = {("front", self.front)}
        facts.update(("near", tile) for tile in (self.front, *self.other_neighbors))
        for item, count in enumerate(self.inventory):
            facts.update(("has", item, threshold) for threshold in range(1, count + 1))
        return frozenset(facts)


@dataclass(frozen=True)
class Effect:
    inventory_delta: tuple[int, ...]
    new_front: int | None

    def apply(self, scene):
        counts = tuple(x + dx for x, dx in zip(scene.inventory, self.inventory_delta, strict=True))
        if any(count < 0 for count in counts):
            return None
        front = scene.front if self.new_front is None else self.new_front
        return Scene(front, scene.other_neighbors, counts)


class OperatorMemory:
    def __init__(self, max_conditions=3):
        if max_conditions < 0:
            raise ValueError("max_conditions must be nonnegative")
        self.max_conditions = max_conditions
        self.examples = defaultdict(set)
        self.hypotheses = defaultdict(dict)

    def observe(self, before, action, after):
        """Update from observations immediately before and after a stationary action."""
        if before.other_neighbors != after.other_neighbors:
            raise ValueError("The local model assumes unchanged surrounding terrain")
        delta = tuple(y - x for x, y in zip(before.inventory, after.inventory, strict=True))
        effect = Effect(delta, after.front if before.front != after.front else None)
        facts = before.facts()
        examples = self.examples[action]
        if (facts, effect) in examples:
            return
        rules = self.hypotheses[action]
        # A failure can arrive before the first success. Keep it as evidence
        # against a newly discovered effect's candidate preconditions.
        if effect not in rules and (any(delta) or effect.new_front is not None):
            candidates = (
                frozenset(group)
                for size in range(min(self.max_conditions, len(facts)) + 1)
                for group in combinations(facts, size)
            )
            rules[effect] = {
                h for h in candidates
                if not any(h.issubset(old_facts) for old_facts, _ in examples)
            }
        for outcome, hypotheses in rules.items():
            rules[outcome] = {h for h in hypotheses if h.issubset(facts) == (outcome == effect)}
        examples.add((facts, effect))

    @staticmethod
    def _status(hypotheses, facts):
        if not hypotheses:
            return "unknown"  # Conflicting observations or missing predicates.
        matches = sum(h.issubset(facts) for h in hypotheses)
        if matches == len(hypotheses):
            return "supported"
        return "uncertain" if matches else "unsupported"

    def assess(self, scene, action, goal_item):
        """Assess an inventory gain under the tested conjunction hypothesis class."""
        facts = scene.facts()
        outcomes = self.hypotheses.get(action, {})
        statuses = set()
        competing_effect = False
        for effect, hypotheses in outcomes.items():
            status = self._status(hypotheses, facts)
            if effect.inventory_delta[goal_item] > 0:
                statuses.add(status)
            elif status != "unsupported":
                competing_effect = True
        if "supported" in statuses and competing_effect:
            return "uncertain"
        for status in ("supported", "uncertain", "unknown", "unsupported"):
            if status in statuses:
                return status
        return "unknown"

    def plan(self, scene, goal_item, max_actions=3):
        """Find a shortest supported sequence yielding a net gain in the target slot."""
        frontier = deque([(scene, ())])
        seen = {scene}
        while frontier:
            current, path = frontier.popleft()
            if len(path) >= max_actions:
                continue
            facts = current.facts()
            for action, outcomes in self.hypotheses.items():
                possible = [(effect, self._status(h, facts)) for effect, h in outcomes.items()]
                possible = [(effect, status) for effect, status in possible if status != "unsupported"]
                if len(possible) != 1 or possible[0][1] != "supported":
                    continue
                successor = possible[0][0].apply(current)
                if successor is None or successor in seen:
                    continue
                next_path = path + (action,)
                if successor.inventory[goal_item] > scene.inventory[goal_item]:
                    return next_path
                seen.add(successor)
                frontier.append((successor, next_path))
        return ()
