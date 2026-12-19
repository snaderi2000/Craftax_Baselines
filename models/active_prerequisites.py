"""Learn when an observed joint edit occurs in one fixed action/tile context.

The finite hypothesis class contains the unconditional rule and conjunctions of
positive anonymous inventory-slot predicates. Query selection can see starting
inventories only. A unique guard is a result conditional on this model class.
"""

from dataclasses import dataclass
from itertools import combinations

import numpy as np


class GuardSpace:
    """Keep all guards consistent with every observed outcome, without weights."""

    def __init__(self, n_fields, max_literals=2):
        if n_fields < 1 or max_literals < 0:
            raise ValueError("Expected positive field count and nonnegative literal limit")
        self.n_fields = n_fields
        width = min(n_fields, max_literals)
        self._guards = tuple(guard for size in range(width + 1)
                             for guard in combinations(range(n_fields), size))
        # The extra column is always true and pads shorter conjunctions.
        self._slots = np.full((len(self._guards), width), n_fields, dtype=np.intp)
        for i, guard in enumerate(self._guards):
            self._slots[i, :len(guard)] = guard
        self._live = np.ones(len(self._guards), dtype=bool)

    @property
    def remaining(self):
        return tuple(self._guards[i] for i in np.flatnonzero(self._live))

    @property
    def identified(self):
        survivors = np.flatnonzero(self._live)
        return self._guards[survivors[0]] if len(survivors) == 1 else None

    def _matches(self, counts):
        counts = np.asarray(counts)
        if counts.ndim != 2 or counts.shape[1] != self.n_fields:
            raise ValueError("Expected a row of inventory counts per candidate")
        if counts.dtype.kind not in "bui" or np.any(counts < 0):
            raise ValueError("Inventory counts must be nonnegative integers")
        present = np.ones((len(counts), self.n_fields + 1), dtype=bool)
        present[:, :self.n_fields] = counts > 0
        return present[:, self._slots[self._live]].all(axis=2)

    def observe(self, counts, happened):
        """Filter using one observed transition. Contradictions empty the space."""
        if np.ndim(happened) != 0 or happened not in (False, True):
            raise ValueError("Expected a binary edit observation")
        matches = self._matches(np.asarray(counts)[None, :])[0]
        self._live[self._live] = matches == bool(happened)

    def predict(self, counts):
        """Return 1 or 0 for unanimous predictions and -1 for insufficient evidence."""
        matches = self._matches(counts)
        prediction = np.full(len(matches), -1, dtype=np.int8)
        if matches.shape[1]:
            votes = matches.sum(axis=1)
            prediction[votes == 0] = 0
            prediction[votes == matches.shape[1]] = 1
        return prediction

    def choose(self, counts, rng):
        """Pick the trial with the largest guaranteed elimination, ties random.

        Return None if no offered trial can distinguish any two surviving
        hypotheses. This may happen with multiple observationally equivalent
        guards when the available candidate pool is restricted.
        """
        matches = self._matches(counts)
        if not len(matches):
            return None
        votes = matches.sum(axis=1)
        eliminated = np.minimum(votes, matches.shape[1] - votes)
        best = eliminated.max()
        return int(rng.choice(np.flatnonzero(eliminated == best))) if best else None


@dataclass(frozen=True)
class EditSignature:
    """Inventory deltas and categorical tile replacements from one demonstration."""

    inventory_delta: tuple
    tile_values: tuple
    n_tiles: int

    @classmethod
    def from_example(cls, before_inventory, before_tiles, after_inventory, after_tiles):
        before = np.asarray(before_inventory, dtype=np.int64)
        after = np.asarray(after_inventory, dtype=np.int64)
        tiles = np.asarray(before_tiles)
        next_tiles = np.asarray(after_tiles)
        if before.ndim != 1 or tiles.ndim != 1 or before.shape != after.shape or tiles.shape != next_tiles.shape:
            raise ValueError("Expected one aligned transition with vector inventories and tiles")
        delta = tuple((after - before).tolist())
        changed = tuple((int(i), int(next_tiles[i])) for i in np.flatnonzero(tiles != next_tiles))
        if not any(delta) and not changed:
            raise ValueError("The demonstration must exhibit an edit")
        return cls(delta, changed, len(tiles))

    def apply(self, before_inventory, before_tiles):
        """Return edited inventory and tile vectors, also supporting batches."""
        counts = np.asarray(before_inventory, dtype=np.int64)
        tiles = np.asarray(before_tiles)
        if counts.ndim not in (1, 2) or tiles.ndim != counts.ndim or counts.shape[:-1] != tiles.shape[:-1]:
            raise ValueError("Expected compatible inventory and terrain rows")
        if counts.shape[-1] != len(self.inventory_delta) or tiles.shape[-1] != self.n_tiles:
            raise ValueError("Observation width disagrees with the demonstration")
        edited_tiles = tiles.copy()
        for index, value in self.tile_values:
            edited_tiles[..., index] = value
        return counts + self.inventory_delta, edited_tiles

    def matches(self, before_inventory, before_tiles, after_inventory, after_tiles):
        predicted_counts, predicted_tiles = self.apply(before_inventory, before_tiles)
        if np.shape(after_inventory) != predicted_counts.shape or np.shape(after_tiles) != predicted_tiles.shape:
            raise ValueError("Successor fields must align with their prediction")
        return (predicted_counts == after_inventory).all(axis=-1) & (predicted_tiles == after_tiles).all(axis=-1)
