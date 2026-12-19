"""Paired linear probes on frozen pre-event representations. See FEWSHOT.md."""

import argparse
import json
from pathlib import Path

import numpy as np


SHOTS = (1, 2, 4, 8)
FEATURES = ("x", "short")
SCORES = ("auroc", "ap", "brier")


def _load(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in (*FEATURES, "event", "episode", "context")}
        if "episode_events" in archive:
            data["episode_events"] = archive["episode_events"]
            if (data["episode_events"].shape != data["event"].shape or
                    data["episode_events"].dtype != np.uint64):
                raise ValueError("Invalid episode event bitset")
    n = data["event"].size
    for name in ("event", "episode", "context"):
        column = data[name]
        if column.shape != (n,) or column.dtype.kind not in "iu":
            raise ValueError(f"{path}: expected one integer {name} per row")
    if np.any((data["event"] < -1) | (data["event"] >= 64)):
        raise ValueError(f"{path}: event IDs must be -1 or 0 through 63")
    for name in FEATURES:
        x = data[name].astype(np.float32)
        if x.shape != (n, 256) or not np.isfinite(x).all():
            raise ValueError(f"{path}: expected finite [N,256] features in {name}")
        # Normalize each row independently. No statistics from withheld examples.
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        data[name] = np.column_stack((x, np.ones(n, np.float32)))  # intercept
    return data


def _draw(rows, episodes, size, repeats, rng):
    """Uniform episodes without replacement, then one random eligible row in each."""
    rows = rows[np.argsort(episodes[rows], kind="stable")]
    _, starts, counts = np.unique(episodes[rows], return_index=True, return_counts=True)
    chosen = np.stack([rng.choice(len(starts), size, replace=False) for _ in range(repeats)])
    return rows[starts[chosen] + rng.integers(counts[chosen])]


def _support(episode, positive, size, negatives, repeats, seed, family, forbidden=None):
    rng = np.random.default_rng([seed, family])
    # Even an unselected occurrence disqualifies its entire episode as a negative.
    excluded = np.isin(episode, episode[positive])
    if forbidden is not None:
        excluded |= forbidden
    pos = _draw(np.flatnonzero(positive), episode, size, repeats, rng)
    neg = _draw(np.flatnonzero(~excluded), episode, negatives, repeats, rng)
    return pos, neg


def _fit(x, pos, neg, steps):
    """Fit one zero-initialized balanced logistic probe per paired support draw."""
    support = x[np.concatenate((pos, neg), axis=1)]
    p, n = pos.shape[1], neg.shape[1]
    y = np.arange(p + n) < p
    weight = np.where(y, 0.5 / p, 0.5 / n).astype(np.float32)
    coef = np.zeros((len(pos), x.shape[1]), np.float32)
    for _ in range(steps):
        logits = np.einsum("rid,rd->ri", support, coef)
        prob = 0.5 + 0.5 * np.tanh(logits * 0.5)
        coef -= np.einsum("ri,rid->rd", (prob - y) * weight, support)
    return coef


def _score(y, logits):
    """Tie-aware AUROC and average precision at distinct score thresholds."""
    order = np.argsort(-logits)
    sorted_scores = logits[order]
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    tp = np.cumsum(y[order])[ends]
    fp = ends + 1 - tp
    recall = tp / tp[-1]
    precision = tp / (ends + 1)
    ap = np.sum(np.diff(recall, prepend=0.0) * precision)
    auc = np.sum(np.diff(fp, prepend=0) * (recall + np.r_[0.0, recall[:-1]]) * 0.5) / fp[-1]
    brier = np.mean((0.5 + 0.5 * np.tanh(logits * 0.5) - y)**2)
    return np.array([auc, ap, brier])


def _paired(y, predictions):
    scores = {name: np.stack([_score(y, s) for s in logits.T])
              for name, logits in predictions.items()}
    scores["x_minus_short"] = scores["x"] - scores["short"]
    return {name: dict(zip(SCORES, values.mean(axis=0).tolist()))
            for name, values in scores.items()}


def _macro(families, split, shot, matched):
    rows = [record["shots"][str(shot)][split] for record in families.values()
            if str(shot) in record["shots"] and split in record["shots"][str(shot)]
            and (not matched or "8" in record["shots"])]
    result = {"families": len(rows)}
    if rows:
        for method in (*FEATURES, "x_minus_short"):
            result[method] = {key: float(np.mean([row[method][key] for row in rows]))
                              for key in SCORES}
    return result


def evaluate(data, *, seed=0, negatives=8, repeats=8, steps=32):
    if min(negatives, repeats, steps) < 1 or seed < 0:
        raise ValueError("negatives, repeats, steps must be positive, seed nonnegative")
    train, test = (_load(Path(data) / f"{name}.npz") for name in ("train", "test"))
    episodes = np.unique(train["episode"])
    if np.intersect1d(episodes, test["episode"]).size:
        raise ValueError("train and test episode IDs overlap")
    familiar = np.isin(test["context"], train["context"])
    families = {}
    for family in range(64):
        positive = train["event"] == family
        y = test["event"] == family
        successes = len(np.unique(train["episode"][positive]))
        forbidden = np.isin(train["episode"], train["episode"][positive])
        if "episode_events" in train:
            forbidden |= (train["episode_events"] & np.uint64(1 << family)) != 0
        eligible_neg = len(np.unique(train["episode"][~forbidden]))
        # A familiar context paired with this event for the first time.
        transfer = familiar & ~np.isin(test["context"], train["context"][positive])
        record = families[str(family)] = dict(
            positive_episodes=successes, negative_episodes=eligible_neg,
            test_positive=int(y.sum()), transfer_rows=int(transfer.sum()),
            transfer_positive=int(y[transfer].sum()), shots={},
        )
        if not successes:
            record["unavailable"] = "no positive training episodes"
        elif eligible_neg < negatives:
            record["unavailable"] = "insufficient negative training episodes"
        elif not y.any() or y.all():
            record["unavailable"] = "test requires both classes"
        if "unavailable" in record:
            continue
        available = [k for k in SHOTS if k <= successes]
        record["insufficient_positive_episodes"] = [k for k in SHOTS if k > successes]
        pos, neg = _support(train["episode"], positive, max(available),
                            negatives, repeats, seed, family, forbidden)
        splits = {"all": slice(None)}
        if y[transfer].any() and not y[transfer].all():
            splits["transfer"] = transfer
        for k in available:
            predictions = {name: test[name] @ _fit(train[name], pos[:, :k], neg, steps).T
                           for name in FEATURES}
            record["shots"][str(k)] = {
                split: _paired(y[idx], {m: scores[idx] for m, scores in predictions.items()})
                for split, idx in splits.items()
            }
    macro = {split: {str(k): {"available": _macro(families, split, k, False),
                              "matched": _macro(families, split, k, True)}
                     for k in SHOTS} for split in ("all", "transfer")}
    return dict(config=dict(seed=seed, negatives=negatives, repeats=repeats, steps=steps,
                            shots=SHOTS, offset=16, train_rows=len(train["event"]),
                            test_rows=len(test["event"])), macro=macro, families=families)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--negatives", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args(argv)
    report = evaluate(args.data, seed=args.seed, negatives=args.negatives,
                      repeats=args.repeats, steps=args.steps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
