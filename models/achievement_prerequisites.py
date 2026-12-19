"""Fit binary condition trees for immediate achievements and a witnessed mining effect."""
import numpy as np

OFFSETS = np.array([(0, 0), (0, -1), (0, 1), (-1, 0), (1, 0)])


def facing_coordinates(s):
    return (s["player_position"] + OFFSETS[s["player_direction"]]).T


def in_bounds(y, x, shape):
    return (y>=0) & (x>=0) & (y<shape[1]) & (x<shape[2])


def read_cells(grid,y,x):
    valid = in_bounds(y,x,grid.shape)
    value = grid[np.arange(len(y)), y.clip(0,grid.shape[1]-1), x.clip(0,grid.shape[2]-1)]
    return np.where(valid,value,False if grid.dtype == bool else -1)


def facing(s, field):
    return read_cells(s[field],*facing_coordinates(s))


def tests(s, actions):
    """Supply named state sensors and generic predicates, without crafting recipes."""
    flags = {}
    def categories(name, values, count):
        for i in range(count):
            flags[f"{name} == {i}"] = values == i
    categories("action", actions, 17)
    categories("facing tile", facing(s, "map"), 17)
    flags["asleep"] = s["is_sleeping"]
    y, x = s["player_position"].T
    rows = np.arange(len(actions))
    around = []
    for dy, dx in ((0,-1),(0,1),(-1,0),(1,0),(-1,-1),(-1,1),(1,-1),(1,1)):
        yy, xx = y+dy, x+dx
        valid = (yy >= 0) & (xx >= 0) & (yy < 64) & (xx < 64)
        around.append(np.where(valid, s["map"][rows,yy.clip(0,63),xx.clip(0,63)], -1))
    around = np.array(around)
    for tile in range(17):
        flags[f"adjacent tile {tile}"] = (around == tile).any(axis=0)
    flags["facing occupied"] = facing(s,"mob_map").astype(bool)
    for species in ("cows","zombies","skeletons"):
        positions = s[f"{species}/position"]
        front = np.stack(facing_coordinates(s),axis=-1)
        flags[f"facing {species}"] = ((positions == front[:,None]).all(axis=-1) & s[f"{species}/mask"]).any(axis=1)
    for name in sorted(s):
        if name.startswith("inventory/") or name in ("player_drink","player_energy","player_food","player_health"):
            for level in range(1,10):
                flags[f"{name} >= {level}"] = s[name] >= level
    return list(flags), np.column_stack(list(flags.values()))


def outcomes(old, new):
    gains = new["achievements"] & ~old["achievements"]
    y, x = facing_coordinates(old)
    mined = ((new["inventory/diamond"] > old["inventory/diamond"]) &
             (read_cells(new["map"],y,x) != read_cells(old["map"],y,x)))
    return np.column_stack([gains, mined])


def fit_tree(x, y, rows, depth=0):
    positives = rows[y[rows]]
    n, k = len(rows), len(positives)
    if depth >= 8 or min(k,n-k) == 0 or n < 4:
        return int(2*k > n)
    # Reduction in squared classification error, equivalent to a binary Gini split.
    count = x[rows].sum(axis=0)
    hit = x[positives].sum(axis=0)
    valid = (count >= 2) & (n-count >= 2)
    gain = hit**2 / np.maximum(count,1) + (k-hit)**2 / np.maximum(n-count,1) - k*k/n
    gain[~valid] = -1
    j = int(gain.argmax())
    if gain[j] <= 1e-9:
        return int(2*k > n)
    chosen = x[rows,j]
    return [j, fit_tree(x,y,rows[chosen],depth+1),fit_tree(x,y,rows[~chosen],depth+1)]


class AchievementRules:
    def __init__(self, code):
        self.code = code

    @classmethod
    def fit(cls, names, x, old_bits, targets):
        trees = []
        for i, y in enumerate(targets.T):
            rows = np.flatnonzero(~old_bits[:,i]) if i < old_bits.shape[1] else np.arange(len(x))
            trees.append(fit_tree(x,y,rows))
        return cls(dict(tests=names,trees=trees))

    def apply(self, x, old_bits):
        out = np.zeros((len(x),len(self.code["trees"])), bool)
        for i, tree in enumerate(self.code["trees"]):
            def visit(node, rows):
                if isinstance(node,int):
                    out[rows,i] = bool(node)
                else:
                    j,yes,no = node
                    mask = x[rows,j]
                    visit(yes, rows[mask])
                    visit(no, rows[~mask])
            visit(tree,np.arange(len(x)))
        out[:,:old_bits.shape[1]] &= ~old_bits
        return out

    def predict(self, state, actions):
        names, x = tests(state,actions)
        if names != self.code["tests"]:
            raise ValueError("Input feature layout differs from saved model")
        return self.apply(x,state["achievements"])
