"""Re-run the 100k audit's exact state-action branches under eight environment keys."""
import json
from pathlib import Path
import sys

import jax
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.branch_scale_state_edits import OUT, JointStateEditProgram, make_craftax_env_from_name, read


def main():
    rng = np.random.default_rng(527999)
    parts = []
    for path in sorted((OUT / "fresh").glob("*.npz")):
        old, actions, _ = read([path])
        rows = np.sort(rng.choice(len(actions), 16, replace=False))
        parts.append({k: v[rows] for k, v in old.items()})
    states = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    n = len(states["timestep"])
    actions = np.tile(np.arange(17, dtype=np.int32), n)
    ix = np.repeat(np.arange(n), 17)
    model = JointStateEditProgram(json.loads((OUT / "program_100000.json").read_text()))
    env = make_craftax_env_from_name("Craftax-Classic-Symbolic-v1", False)
    _, schema = jax.eval_shape(lambda k: env.reset(k, env.default_params), jax.random.PRNGKey(0))
    fields, tree = jax.tree_util.tree_flatten_with_path(schema)
    names = ["/".join(seg.name for seg in path) for path, _ in fields]

    def advance(k, s, a):
        obs, new, reward, done, _ = env.step(k, s, a, env.default_params)
        return new, obs, reward, done

    step = jax.jit(jax.vmap(advance))
    keys = [np.asarray(jax.random.split(jax.random.PRNGKey(527998 + j), n)) for j in range(8)]
    totals = {}
    for start in range(0, len(actions), 128):
        sl = slice(start, start + 128)
        rows = ix[sl]
        old = {k: v[rows] for k, v in states.items()}
        batch = tree.unflatten([old[k] for k in names])
        pred = model.predict_batch(old, actions[sl])
        call = (pred["achievements"] & ~old["achievements"]).any(axis=1)
        ever = np.zeros(len(rows), bool)
        same = {field: np.ones(len(rows), bool) for field in ("raw_except_rng", "visible", "mechanics", "achievements", "reward", "done")}
        for j, key in enumerate(keys):
            nxt, obs, rew, done = step(key[rows], batch, actions[sl])
            data = dict(zip(names, map(np.asarray, jax.tree_util.tree_leaves(nxt))))
            data.update(visible=np.asarray(obs), reward=np.asarray(rew), done=np.asarray(done))
            gain = (data["achievements"] & ~old["achievements"]).any(axis=1)
            ever |= gain
            if j == 0:
                ref = data
                first_false = call & ~gain
                continue
            for k, v in data.items():
                match = (v == ref[k]).reshape(len(rows), -1).all(axis=1)
                if k in same:
                    same[k] &= match
                if k in names and k != "state_rng":
                    same["raw_except_rng"] &= match
                if k in ("achievements", "map") or k.startswith("inventory/"):
                    same["mechanics"] &= match
        for k, v in {**same, "predicted_gain": call, "first_false": first_false,
                     "first_false_and_no_gain_in_eight": first_false & ~ever}.items():
            totals[k] = totals.get(k, 0) + int(v.sum())
    previous = json.loads((OUT / "counterfactual.json").read_text())["100000"]
    assert totals["first_false"] == previous["gain_calls"] - previous["true_positive_gain_calls"]
    report = dict(states=n, branches=len(actions), keys_per_branch=len(keys), counts=totals)
    (OUT / "randomness_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    main()
