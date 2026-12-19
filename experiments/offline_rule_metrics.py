"""Held-out scoring and action-only baselines for an offline symbolic edit model.

Columns before n_inventory are integer inventories (or deltas relative to zero).
The remaining columns are categorical tile values. COPY is the current value of
each field, or a fixed no-edit code if the arrays already represent edits.
"""

from dataclasses import dataclass

import numpy as np


def _score_fields(actual, predicted, copy_values, valid):
    true_event = valid & (actual != copy_values)
    predicted_event = valid & (predicted != copy_values)
    both = true_event & predicted_event
    equal = actual == predicted

    n_true = int(true_event.sum())
    n_predicted = int(predicted_event.sum())
    n_both = int(both.sum())
    correct = int((both & equal).sum())
    valid_cells = int(valid.sum())
    exact_cells = int((valid & equal).sum())
    return {
        "valid_cells": valid_cells,
        "exact_cells": exact_cells,
        "exact_cell_rate": _rate(exact_cells, valid_cells),
        "true_events": n_true,
        "predicted_events": n_predicted,
        "correct_value": correct,
        "wrong_value": n_both - correct,
        "missed": n_true - n_both,
        "false_triggers": n_predicted - n_both,
        "detection_precision": _rate(n_both, n_predicted),
        "detection_recall": _rate(n_both, n_true),
        "edit_precision": _rate(correct, n_predicted),
        "edit_recall": _rate(correct, n_true),
        "edit_f1": _rate(2 * correct, n_true + n_predicted),
    }


def _rate(count, total):
    return count / total if total else None


def _layout(actual, copy_values, valid, n_inventory):
    actual = np.asarray(actual)
    if actual.ndim != 2 or not 0 <= n_inventory <= actual.shape[1] or not actual.shape[1]:
        raise ValueError("Expected a row-by-field matrix with a valid inventory column count")
    copy_values = np.broadcast_to(copy_values, actual.shape)
    valid = np.broadcast_to(True if valid is None else np.asarray(valid, dtype=bool), actual.shape)
    return actual, copy_values, valid


def score_predictions(actual, predicted, copy_values, valid=None, n_inventory=12):
    """Score on identical observed row/field pairs. Precision is null when undefined.

    A wrong replacement is one detected edit and zero exact edits. Transition
    accuracy requires every valid field in that row to match. All-masked rows
    are excluded. Fully observed row counts show the effect of partial masks.
    """
    actual, copy_values, valid = _layout(actual, copy_values, valid, n_inventory)
    predicted = np.asarray(predicted)
    if predicted.shape != actual.shape:
        raise ValueError("Predictions and targets must have the same row/field shape")
    scores = {}
    for name, cols in (("all", slice(None)), ("inventory", slice(n_inventory)),
                       ("terrain", slice(n_inventory, None))):
        scores[name] = _score_fields(actual[:, cols], predicted[:, cols], copy_values[:, cols], valid[:, cols])

    observed = valid.any(axis=1)
    fully_observed = valid.all(axis=1)
    changed = (valid & (actual != copy_values)).any(axis=1)
    exact = observed & ((actual == predicted) | ~valid).all(axis=1)
    n_exact = int(exact.sum())
    n_observed = int(observed.sum())
    n_changed = int(changed.sum())
    n_changed_exact = int((changed & exact).sum())
    scores["transitions"] = {
        "evaluated": n_observed,
        "exact": n_exact,
        "exact_rate": _rate(n_exact, n_observed),
        "changed": n_changed,
        "changed_exact": n_changed_exact,
        "changed_exact_rate": _rate(n_changed_exact, n_changed),
        "fully_observed": int(fully_observed.sum()),
        "fully_observed_exact": int((fully_observed & exact).sum()),
    }
    return scores


@dataclass
class ActionBaseline:
    """One training-fitted edit per action and output, with COPY by default."""

    n_fields: int
    n_inventory: int
    edits: dict

    def predict(self, actions, copy_values):
        actions = np.asarray(actions)
        if actions.ndim != 1:
            raise ValueError("Expected a one-dimensional action array")
        result = np.broadcast_to(copy_values, (len(actions), self.n_fields)).astype(np.int64, copy=True)
        for action, edits in self.edits.items():
            rows = actions == action
            for field, value in edits.items():
                if field < self.n_inventory:
                    result[rows, field] += value
                else:
                    result[rows, field] = value
        return result


def fit_action_baseline(actions, actual, copy_values, valid=None, n_inventory=12):
    """Fit only on training rows. Select the most accurate action/field edit.

    Each action/output chooses COPY, an observed inventory delta, or an observed
    terrain replacement. COPY wins ties and handles unseen actions/outputs. For
    terrain the score of SET(v) includes unchanged rows already equal to v.
    """
    actual, copy_values, valid = _layout(actual, copy_values, valid, n_inventory)
    actions = np.asarray(actions)
    if actions.shape != (len(actual),):
        raise ValueError("Expected one action per training row")
    if actual.dtype.kind not in 'iu' or copy_values.dtype.kind not in 'iu':
        raise ValueError("Expected integer-valued inventory and terrain codes")

    edits = {}
    for action in np.unique(actions):
        action_rows = actions == action
        action_edits = {}
        for field in range(actual.shape[1]):
            rows = action_rows & valid[:, field]
            target = actual[rows, field].astype(np.int64, copy=False)
            current = copy_values[rows, field].astype(np.int64, copy=False)
            changed = target != current
            if not changed.any():
                continue
            codes = target - current if field < n_inventory else target
            values, counts = np.unique(codes, return_counts=True)
            best = int(counts.argmax())
            if counts[best] > len(current) - changed.sum():
                action_edits[field] = int(values[best])
        if action_edits:
            edits[int(action)] = action_edits
    return ActionBaseline(actual.shape[1], n_inventory, edits)
