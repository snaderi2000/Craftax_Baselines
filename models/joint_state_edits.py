"""Search for guarded, simultaneous state edits on top of a learned background program."""
from collections import Counter

import numpy as np

from models.induced_state_edits import StateEditProgram, address, evaluate_guards, inputs, make_guards, scalar


def channels(state):
    """The search footprint is explicit. The effect combinations within it are learned."""
    result = []
    for name, array in state.items():
        if name.startswith("inventory/") or name == "achievements":
            result.extend([name, i] for i in range(array[0].size))
    result.extend(["map", dy, dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    return result


def locations(state, layout):
    for spec in layout:
        if len(spec) == 2:
            yield None
        else:
            name, dy, dx = spec
            yield address(state, ["player_position", 0, dy, dx], state[name].shape[1:])


def gather(state, layout, positions):
    n = len(next(iter(state.values())))
    values = []
    for spec, loc in zip(layout, positions):
        if loc is None:
            values.append(scalar(state, *spec))
        else:
            y, x, valid = loc
            values.append(np.where(valid, state[spec[0]][np.arange(n), y, x], -1))
    return np.column_stack(values).astype(np.float64)


def discover_groups(state, successor, focal):
    """Cluster remaining channels by overlap of their edit times on training worlds."""
    reserved = set(map(tuple, focal))
    layout = []
    for name, values in state.items():
        if values.shape[1:] == (64, 64):
            specs = [[name, dy, dx] for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        else:
            specs = [[name, i] for i in range(values[0].size)]
        layout.extend(s for s in specs if tuple(s) not in reserved)
    loc = list(locations(state, layout))
    changed = (gather(state, layout, loc) != gather(successor, layout, loc)).astype(np.float32)
    overlap = changed.T @ changed
    freq = overlap.diagonal().copy()
    similarity = overlap / np.maximum(1, freq[:, None] + freq - overlap)
    np.fill_diagonal(similarity, 0)
    groups = {i: [i] for i in range(len(layout))}
    while similarity.max() >= 0.20:
        i, j = np.unravel_index(similarity.argmax(), similarity.shape)
        if len(groups[i]) + len(groups[j]) <= 8:
            groups[i].extend(groups.pop(j))
            similarity[i] = np.minimum(similarity[i], similarity[j])
            similarity[:, i] = similarity[i].copy()
            similarity[j] = 0
            similarity[:, j] = 0
        similarity[i, j] = similarity[j, i] = 0
    return [[layout[i] for i in ids] for ids in groups.values() if len(ids) > 1]


def signature(before, after, ops):
    edits = []
    for i in np.flatnonzero(before != after):
        op = ops[i]
        value = after[i] - before[i] if op == "add" else after[i]
        edits.append((int(i), op, float(value)))
    return tuple(edits)


def execute(before, patch, dtypes):
    after = before.copy()
    for i, operation, value in patch:
        column = before[:, i] + value if operation == "add" else np.full(len(before), value)
        dtype = dtypes[i]
        if dtype.kind in "iu":
            limits = np.iinfo(dtype)
            column = np.where((column >= limits.min) & (column <= limits.max), column, before[:, i])
        after[:, i] = column.astype(dtype)
    return after


def search_tree(flags, scores, rows, depth=0):
    totals = scores[rows].sum(axis=0)
    best = int(totals.argmax())
    if depth >= 7 or len(rows) < 8:
        return best
    tests = flags[rows].astype(np.float32)
    support = tests.sum(axis=0)
    yes = tests.T @ scores[rows]
    gain = yes.max(axis=1) + (totals - yes).max(axis=1) - totals[best]
    gain[(support < 4) | (len(rows) - support < 4)] = -1
    g = int(gain.argmax())
    if gain[g] < 3:
        return best
    passing = flags[rows, g]
    return [g, search_tree(flags, scores, rows[passing], depth + 1),
            search_tree(flags, scores, rows[~passing], depth + 1)]


class JointStateEditProgram:
    def __init__(self, code):
        self.code = code
        self.background = StateEditProgram(code["background"])

    @classmethod
    def fit(cls, background, state, actions, successor):
        cols = inputs(state, actions)
        guards = make_guards(cols)
        flags = evaluate_guards(guards, cols)
        baseline = background.predict_batch(state, actions)
        focal = channels(state)
        layouts = [focal, *discover_groups(state, successor, focal)]
        groups = [cls.fit_group(layout, state, actions, successor, baseline, flags) for layout in layouts]
        return cls(dict(background=background.code, groups=groups, guards=guards))

    @staticmethod
    def fit_group(layout, state, actions, successor, baseline, flags):
        positions = list(locations(state, layout))
        before = gather(state, layout, positions)
        truth = gather(successor, layout, positions)
        base = gather(baseline, layout, positions)
        dtypes = [state[s[0]].dtype for s in layout]
        ops = ["set" if loc is not None or dtype.kind == "b" else "add"
               for loc, dtype in zip(positions, dtypes)]
        valid = np.column_stack([p[2] if p is not None else np.ones(len(actions), bool)
                                 for p in positions])
        arms = {}
        for a in np.unique(actions):
            rows = np.flatnonzero(actions == a)
            counts = Counter(signature(before[i], truth[i], ops) for i in rows)
            patches = [p for p, n in counts.most_common() if n >= 3]
            # Column zero delegates to the original program and wins ties.
            # All candidates agree outside the footprint, so the difference
            # in these errors equals the difference in full-state Hamming loss.
            errors = [np.count_nonzero(base[rows] != truth[rows], axis=1)]
            for patch in patches:
                candidate = execute(before[rows], patch, dtypes)
                errors.append(np.count_nonzero((candidate != truth[rows]) & valid[rows], axis=1))
            scores = -np.column_stack(errors).astype(np.float32)
            tree = search_tree(flags[rows], scores, np.arange(len(rows)))
            arms[str(int(a))] = dict(patches=patches, tree=tree)
        return dict(layout=layout, arms=arms)

    def predict_batch(self, state, actions, *, trace=False):
        actions = np.asarray(actions)
        result = self.background.predict_batch(state, actions)
        flags = evaluate_guards(self.code["guards"], inputs(state, actions))
        choices = [self.apply_group(state, actions, result, flags, group) for group in self.code["groups"]]
        return (result, choices) if trace else result

    @staticmethod
    def apply_group(state, actions, result, flags, group):
        layout = group["layout"]
        dtypes = [state[s[0]].dtype for s in layout]
        positions = list(locations(state, layout))
        before = gather(state, layout, positions)
        chosen = np.zeros(len(actions), dtype=np.int32)

        def visit(rows, node):
            if isinstance(node, int):
                chosen[rows] = node
            else:
                guard, yes, no = node
                mask = flags[rows, guard]
                visit(rows[mask], yes)
                visit(rows[~mask], no)

        for action, arm in group["arms"].items():
            active = np.flatnonzero(actions == int(action))
            visit(active, arm["tree"])
            for label in np.unique(chosen[active]):
                if label == 0:
                    continue
                rows = active[chosen[active] == label]
                values = execute(before[rows], arm["patches"][label - 1], dtypes)
                for i, (spec, loc) in enumerate(zip(layout, positions)):
                    if loc is None:
                        scalar(result, *spec)[rows] = values[:, i]
                    else:
                        y, x, valid = loc
                        keep = valid[rows]
                        r = rows[keep]
                        result[spec[0]][r, y[r], x[r]] = values[keep, i]
        return chosen

    def step(self, state, action):
        batch = {k: np.asarray(v)[None] for k, v in state.items()}
        return {k: v[0] for k, v in self.predict_batch(batch, [action]).items()}
