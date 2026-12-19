"""Discover anonymous codes for short trajectories and train an observation-only worker.

The retrospective encoder sees a complete clip. Only the worker and an externally
selected integer code are used to choose live actions. The archive contains exact
local observations in packed form, so training and inference use identical inputs.
"""
import argparse
import csv
import fcntl
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "concept_mapping/runs/lava_only_gru_concat_dp2_10b_seed50/world_transitions_1000"
HORIZON = 20
N_CODES = 16
N_ACTIONS = 17
GRID = 1323
OBS = 1345
TILES = 21
STATS = 22
PHASES = 4
PHASE = HORIZON // PHASES
OBS_SUMMARY = TILES + STATS


def _write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def _write_npz(path, data):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as output:
        np.savez_compressed(output, **data)
    os.replace(tmp, path)


def load_encoder(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in ("mean", "scale", "centers")}


def load_worker(path):
    import jax.numpy as jnp

    with np.load(path, allow_pickle=False) as archive:
        expected = {"obs_w": (OBS, 64), "obs_b": (64,), "action_w": (N_CODES, 64, N_ACTIONS),
                    "action_b": (N_CODES, N_ACTIONS)}
        params = {}
        for k, shape in expected.items():
            a = archive[k]
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError(f"Invalid worker parameter {k}: {a.shape} {a.dtype}")
            params[k] = jnp.asarray(a)
    return params


def worker_residual(params, obs, code):
    """Add to frozen SRU logits. A negative/null code always reproduces the parent."""
    import jax.numpy as jnp

    code = jnp.asarray(code, dtype=jnp.int32)
    valid = (code >= 0) & (code < N_CODES)
    safe = jnp.clip(code, 0, N_CODES - 1)
    h = jnp.tanh(obs[..., :OBS] @ params["obs_w"] + params["obs_b"])
    w = params["action_w"]
    b = params["action_b"]
    # Linear centering removes the behavior cloner's common policy for every state.
    logits = jnp.einsum("...h,...ha->...a", h, w[safe] - w.mean(axis=0)) + b[safe] - b.mean(axis=0)
    return jnp.where(valid[..., None], logits, 0.0)


def _phase_descriptors(xp, phase_observations, actions):
    leading = actions.shape[:-1]
    terrain = phase_observations[..., :GRID].reshape(*leading, PHASES + 1, 63, TILES).mean(axis=-2)
    stats = phase_observations[..., GRID:OBS]
    summary = xp.concatenate((terrain, stats), axis=-1)
    hist = xp.eye(N_ACTIONS, dtype=xp.float32)[actions].reshape(*leading, PHASES, PHASE, N_ACTIONS).mean(axis=-2)
    features = xp.concatenate((hist, summary[..., 1:, :] - summary[..., :-1, :]), axis=-1)
    return features.reshape(*leading, PHASES * (N_ACTIONS + OBS_SUMMARY)), summary


def _scaled(xp, encoder, descriptors):
    return xp.clip((descriptors - encoder["mean"]) / encoder["scale"], -5.0, 5.0)


def _nearest(xp, vectors, centers):
    # The squared norm of vectors cancels when comparing cluster distances.
    return xp.argmin(xp.sum(centers * centers, axis=-1) - 2 * (vectors @ centers.T), axis=-1)


def _encode(xp, encoder, obs, actions):
    obs, actions = xp.asarray(obs), xp.asarray(actions, dtype=xp.int32)
    if obs.shape[-2] != HORIZON + 1 or actions.shape[-1] != HORIZON or obs.shape[-1] < OBS:
        raise ValueError(f"Expected (...,21,1345+) and (...,20), got {obs.shape} and {actions.shape}")
    desc, _ = _phase_descriptors(xp, obs[..., ::PHASE, :OBS], actions)
    return _nearest(xp, _scaled(xp, encoder, desc), encoder["centers"])


def encode_trajectory(encoder, obs, actions):
    return _encode(np, encoder, obs, actions)


def encode_trajectory_jax(encoder, obs, actions):
    import jax.numpy as jnp
    return _encode(jnp, encoder, obs, actions)


def _split(rows, seed, limit):
    if len({r["initial_map_sha256"] for r in rows}) != len(rows):
        raise ValueError("The archive contains duplicate initial maps; split by shared map before training")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(rows))
    if limit:
        order = order[:limit]
    size = len(order)
    if size < 5:
        raise ValueError("Provide at least five distinct worlds")
    n_hold = max(1, size // 10)
    return [(rows[i], 0 if j < size - 2*n_hold else 1 if j < size - n_hold else 2)
            for j, i in enumerate(order)]


class Archive:
    """Retain packed frames in host memory and index nonoverlapping within-world clips."""
    def __init__(self, path, limit, split_seed):
        with (path / "episodes.csv").open() as f:
            selected = _split(list(csv.DictReader(f)), split_seed, limit)
        total_frames = sum(int(r["length"]) + 1 for r, _ in selected)
        self.bits = np.empty((total_frames, (GRID + 7) // 8), np.uint8)
        self.stats = np.empty((total_frames, STATS), np.float32)
        self.actions = np.empty(total_frames, np.uint8)
        self.starts, self.worlds, self.times, self.splits = [], [], [], []
        self.features, self.initial, self.effects, self.displacement = [], [], [], []
        self.manifest = []
        offset = 0
        for row, split in selected:
            world, length = int(row["episode"]), int(row["length"])
            with np.load(path / row["file"], allow_pickle=False) as ep:
                bits, stats, actions, dones = (ep[k] for k in ("local_bits", "local_stats", "actions", "dones"))
                position = ep["player_position"]  # Used only for retrospective evaluation.
            if (len(actions) != length or len(bits) != length + 1 or len(stats) != length + 1
                    or dones.shape != (length,) or dones[:-1].any() or not dones[-1]):
                raise ValueError(f"Unexpected termination/length in {row['file']}")
            section = slice(offset, offset + length + 1)
            self.bits[section] = bits
            self.stats[section] = stats
            self.actions[offset:offset+length] = actions
            self.actions[offset+length] = 0
            phase_rng = np.random.default_rng([split_seed, world])
            first = int(phase_rng.integers(HORIZON))
            starts = np.arange(first, length-HORIZON, HORIZON, dtype=np.int32)
            if len(starts):
                phases = starts[:, None] + np.arange(0, HORIZON + 1, PHASE)
                frames = starts[:, None] + np.arange(HORIZON)
                phase_obs = np.concatenate((np.unpackbits(bits[phases], axis=-1, count=GRID), stats[phases]), axis=-1)
                desc, summary = _phase_descriptors(np, phase_obs, actions[frames])
                self.features.append(desc)
                self.initial.append(summary[:, 0])
                self.effects.append(summary[:, -1] - summary[:, 0])
                self.starts.append(offset + starts)
                self.times.append(starts)
                self.worlds.append(np.full(len(starts), world, np.int32))
                self.splits.append(np.full(len(starts), split, np.uint8))
                self.displacement.append(position[starts+HORIZON].astype(np.int16) - position[starts])
            self.manifest.append({"episode": world, "map": row["initial_map_sha256"], "split": int(split),
                                  "transitions": length, "clips": len(starts), "first_clip": first})
            offset += length + 1
        for name in ("features", "initial", "effects", "starts", "worlds", "times", "splits", "displacement"):
            setattr(self, name, np.concatenate(getattr(self, name)))
        self.groups = [np.flatnonzero(self.splits == s) for s in range(3)]
        if min(map(len, self.groups)) == 0 or len(self.groups[0]) < N_CODES:
            raise ValueError("Each split needs eligible clips and training needs at least 16")


def fit_encoder(features, train_ids, rng, passes, limit):
    sample = features[rng.choice(train_ids, min(limit, len(train_ids)), replace=False)]
    mean = sample.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = sample.std(axis=0, dtype=np.float64).astype(np.float32)
    # Frequencies, local tile fractions and game-normalized stats have different units.
    floors = np.tile(np.repeat(np.array([0.05, 1.0/63, 0.02], np.float32), [N_ACTIONS, TILES, STATS]), PHASES)
    encoder = {"mean": mean, "scale": np.maximum(std, floors)}
    scaled = _scaled(np, encoder, sample)
    pool = scaled[rng.choice(len(scaled), min(8192, len(scaled)), replace=False)]
    centers = [pool[rng.integers(len(pool))]]
    distance = np.full(len(pool), np.inf)
    for _ in range(1, N_CODES):
        distance = np.minimum(distance, np.square(pool - centers[-1]).sum(axis=1))
        probabilities = distance / distance.sum() if distance.sum() else None
        centers.append(pool[rng.choice(len(pool), p=probabilities)])
    centers = np.array(centers)
    for _ in range(passes):
        assignment = _nearest(np, scaled, centers)
        for code in range(N_CODES):
            members = scaled[assignment == code]
            centers[code] = members.mean(axis=0) if len(members) else pool[rng.integers(len(pool))]
    encoder["centers"] = centers
    return encoder


def _all_codes(encoder, features):
    batches = [features[i:i+4096] for i in range(0, len(features), 4096)]
    return np.concatenate([_nearest(np, _scaled(np, encoder, b), encoder["centers"]) for b in batches]).astype(np.int32)


def _init_worker(seed):
    rng = np.random.default_rng(seed)
    obs_w = rng.normal(0.0, 1.0 / np.sqrt(OBS), size=(OBS, 64)).astype(np.float32)
    head = rng.normal(0.0, 1.0 / 8, size=(1, 64, N_ACTIONS)).astype(np.float32)
    return {"obs_w": obs_w, "obs_b": np.zeros(64, np.float32),
            "action_w": np.repeat(head, N_CODES, axis=0), "action_b": np.zeros((N_CODES, N_ACTIONS), np.float32)}


def _decode_frames(bits, stats):
    import jax.numpy as jnp
    return jnp.concatenate((jnp.unpackbits(bits, axis=-1, count=GRID), stats), axis=-1)


def _worker_logits(params, obs, codes):
    import jax.numpy as jnp
    h = jnp.tanh(obs @ params["obs_w"] + params["obs_b"])
    return jnp.einsum("bth,bha->bta", h, params["action_w"][codes]) + params["action_b"][codes, None]


def _compiled_workers(lr):
    import jax
    import jax.numpy as jnp
    import optax

    if not hasattr(jax, "tree"):
        # The project V100 environment pairs JAX 0.4.23 with a newer Optax.
        from types import SimpleNamespace
        jax.tree = SimpleNamespace(map=jax.tree_util.tree_map, leaves=jax.tree_util.tree_leaves,
                                   structure=jax.tree_util.tree_structure, reduce=jax.tree_util.tree_reduce)
    optimizer = optax.adam(lr)

    def nll(logits, actions):
        return -jnp.take_along_axis(jax.nn.log_softmax(logits), actions[..., None], axis=-1)[..., 0]

    def loss(p, obs, action, code, weights):
        logits = _worker_logits(p, obs, code)
        per_clip = nll(logits, action).mean(axis=-1)
        acc = (jnp.argmax(logits, axis=-1) == action).mean(axis=-1)
        return (per_clip * weights).sum() / weights.sum(), (acc * weights).sum() / weights.sum()

    def one(p, opt, obs, acts, codes, weights):
        (nll, accuracy), grad = jax.value_and_grad(loss, has_aux=True)(p, obs, acts, codes, weights)
        updates, opt = optimizer.update(grad, opt)
        return optax.apply_updates(p, updates), opt, jnp.array([nll, accuracy])

    @jax.jit
    def train(p, opt, q, opt_q, bits, stats, action, code, shuffled, weights):
        obs = _decode_frames(bits, stats)
        p, opt, met = one(p, opt, obs, action, code, weights)
        q, opt_q, met_q = one(q, opt_q, obs, action, shuffled, weights)
        return p, opt, q, opt_q, jnp.stack((met, met_q))

    @jax.jit
    def evaluate(p, q, bits, stats, acts, code, shuffled):
        obs = _decode_frames(bits, stats)
        def per_clip(model, c):
            logits = _worker_logits(model, obs, c)
            return jnp.stack((nll(logits, acts).mean(-1),
                              (logits.argmax(-1) == acts).mean(-1)), axis=-1)
        return jnp.stack((per_clip(p, code), per_clip(p, shuffled), per_clip(q, code)))
    return optimizer, train, evaluate


def _batches(ids, batch_size):
    for start in range(0, len(ids), batch_size):
        actual = ids[start:start+batch_size]
        count = len(actual)
        if count < batch_size:
            actual = np.pad(actual, (0, batch_size - count), mode="edge")
        yield actual, count


def _frames(data, ids, ticks):
    index = data.starts[ids, None] + ticks
    return data.bits[index], data.stats[index], data.actions[index].astype(np.int32)


def _atomic_export(out, p, q):
    for name, w in (("worker.npz", p), ("control_worker.npz", q)):
        _write_npz(out / name, {k: np.asarray(v) for k, v in w.items()})


def train_workers(data, codes, args, out, started):
    import jax
    import jax.numpy as jnp

    opt, update, evaluate = _compiled_workers(args.lr)
    p = jax.tree_util.tree_map(jnp.asarray, _init_worker(args.seed))
    q, opt_p, opt_q = p, opt.init(p), opt.init(p)
    rng = np.random.default_rng(args.seed + 2)
    train_ids = data.groups[0]
    history = []
    for epoch in range(args.epochs):
        ids = rng.permutation(train_ids)
        # Independent permutation over the whole train split per pass, with exact marginal counts.
        shuffled_codes = np.empty_like(codes)
        shuffled_codes[ids] = codes[rng.permutation(train_ids)]
        sums = 0.0
        for subset, count in _batches(ids, args.batch_size):
            if args.frames_per_clip == HORIZON:
                ticks = np.arange(HORIZON)
            else:
                ticks = np.argsort(rng.random((len(subset), HORIZON)), axis=1)[:, :args.frames_per_clip]
            bits, stats, acts = _frames(data, subset, ticks)
            p, opt_p, q, opt_q, metrics = update(p, opt_p, q, opt_q, bits, stats, acts, codes[subset],
                shuffled_codes[subset], (np.arange(len(subset)) < count).astype(np.float32))
            sums += metrics * count
        train_metrics = np.asarray(sums) / len(train_ids)
        row = {"epoch": epoch + 1, "seconds": time.monotonic()-started,
               "factual_nll": float(train_metrics[0,0]), "factual_accuracy": float(train_metrics[0,1]),
               "control_nll": float(train_metrics[1,0]), "control_accuracy": float(train_metrics[1,1])}
        history.append(row)
        _write_json(out / "progress.json", {"stage": "worker_training", **row})
        print(json.dumps(row), flush=True)
    _atomic_export(out, p, q)
    reports = {}
    for group, ids in zip(("validation", "test"), data.groups[1:]):
        permutation = rng.permutation(codes[ids])
        shuffled = np.zeros_like(codes)
        shuffled[ids] = permutation
        outputs = []
        for subset, count in _batches(ids, args.batch_size):
            bits, stats, acts = _frames(data, subset, np.arange(HORIZON))
            results = evaluate(p, q, bits, stats, acts, codes[subset], shuffled[subset])
            outputs.append(np.asarray(results)[:, :count])
        metrics = np.concatenate(outputs, axis=1)
        names = ("true_code", "shuffled_at_test", "shuffled_training_control")
        reports[group] = {k: {"nll": float(m[:, 0].mean()), "accuracy": float(m[:, 1].mean())}
                          for k, m in zip(names, metrics)}
    return history, reports


def _effect_prediction(data, codes):
    # This is retrospective: the predictor that gets z is allowed to describe a completed clip.
    train = data.groups[0]
    mean = data.initial[train].mean(0)
    std = np.maximum(data.initial[train].std(0), 0.02)
    target_std = np.maximum(data.effects[train].std(0), 0.02)
    x = (data.initial - mean) / std
    y = data.effects / target_std
    reports = {}
    for name, with_code in (("start_only", False), ("start_and_hindsight_code", True)):
        parts = [np.ones((len(x), 1), np.float32), x]
        if with_code:
            parts.append(np.eye(N_CODES, dtype=np.float32)[codes])
        design = np.concatenate(parts, axis=1)
        features = design[train]
        gram = (features.T @ features).astype(np.float64)
        gram.flat[::len(gram)+1] += 1.0
        beta = np.linalg.solve(gram, features.T @ y[train]).astype(np.float32)
        reports[name] = {}
        for group, ids in zip(("validation", "test"), data.groups[1:]):
            error = np.mean(np.square(design[ids] @ beta - y[ids]), axis=0)
            reports[name][group] = {"terrain_entity": float(error[:TILES].mean()),
                                    "all_player_stats": float(error[TILES:].mean()),
                                    "inventory": float(error[TILES:TILES+12].mean()),
                                    "vitals": float(error[TILES+12:TILES+16].mean())}
    return reports


def _heldout_examples(data, codes, encoder, out):
    test = data.groups[2]
    records, examples = [], []
    selections = []
    rng = np.random.default_rng(101)
    for code in range(N_CODES):
        ids = test[codes[test] == code]
        record = {"code": code, "test_clips": len(ids), "test_worlds": int(len(np.unique(data.worlds[ids])))}
        if len(ids):
            effects = data.effects[ids, TILES:]
            displacement = data.displacement[ids]
            record.update(
                mean_stat_change=effects.mean(0).tolist(),
                stat_increase_rate=(effects > 1e-5).mean(0).tolist(),
                stat_decrease_rate=(effects < -1e-5).mean(0).tolist(),
                mean_tile_fraction_change=data.effects[ids, :TILES].mean(0).tolist(),
                mean_displacement_rc=displacement.mean(0).tolist(),
                mean_manhattan_displacement=float(np.abs(displacement).sum(1).mean()),
                zero_displacement_rate=float((displacement == 0).all(1).mean()),
                action_frequency=data.features[ids].reshape(len(ids), PHASES, -1)[:, :, :N_ACTIONS].mean((0, 1)).tolist())
            diff = _scaled(np, encoder, data.features[ids]) - encoder["centers"][code]
            typical = ids[np.argmin(np.square(diff).sum(1))]
            alternatives = ids[data.worlds[ids] != data.worlds[typical]]
            chosen = [("nearest_centroid", typical)]
            if len(alternatives):
                chosen.append(("random_other_world", rng.choice(alternatives)))
            for role, idx in chosen:
                examples.append({"row": len(selections), "code": code, "selection": role,
                                 "episode": int(data.worlds[idx]), "start": int(data.times[idx])})
                selections.append(idx)
        records.append(record)
    indices = data.starts[np.array(selections, dtype=np.int32), None] + np.arange(HORIZON+1)
    _write_npz(out / "example_clips.npz", {"local_bits": data.bits[indices], "local_stats": data.stats[indices],
              "actions": data.actions[indices[:, :-1]], "codes": codes[selections],
              "episode": data.worlds[selections], "start": data.times[selections]})
    _write_json(out / "example_clips.json", examples)
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--split-seed", type=int, default=17026)
    parser.add_argument("--max-worlds", type=int, default=0, help="0 selects the full archive")
    parser.add_argument("--batch-size", type=int, default=128, help="Number of distinct clips per worker update")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--frames-per-clip", type=int, default=4, help="Worker action samples per clip per epoch")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--kmeans-passes", type=int, default=12)
    parser.add_argument("--kmeans-limit", type=int, default=120000, help="Training clips used to fit prototypes")
    args = parser.parse_args()
    if (args.batch_size < 1 or args.epochs < 1 or not 1 <= args.frames_per_clip <= HORIZON or args.lr <= 0
            or args.kmeans_passes < 1 or args.kmeans_limit < N_CODES or args.max_worlds < 0):
        parser.error("Invalid batch size, learning rate, training passes, clip sample or archive limit")

    import jax
    jax.config.update("jax_platforms", "cpu" if args.device == "cpu" else "cuda")
    start = time.monotonic()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (out / "metrics.json").exists() or any((out / name).exists() for name in ("worker.npz", "control_worker.npz")):
            raise FileExistsError(f"Offline workers or a completed report already exist at {out}")
        devices = [str(d) for d in jax.devices()]
        if jax.default_backend() != args.device:
            raise RuntimeError(f"Requested {args.device}, got {devices}")
        _write_json(out / "progress.json", {"stage": "loading_archive", "devices": devices})
        print(f"Loading {args.archive} on {devices}", flush=True)
        data = Archive(args.archive, args.max_worlds, args.split_seed)
        args_json = {key: str(v) if isinstance(v, Path) else v for key, v in vars(args).items()}
        counts = {name: len(indices) for name, indices in zip(("train","validation","test"), data.groups)}
        manifest = {"args": args_json, "devices": devices, "clip_length": HORIZON, "codes": N_CODES,
            "descriptor": "Four ordered 5-step action histograms, changes in observed tile/entity fractions and 22 local stats. No rewards, achievements, absolute position or offscreen information.",
            "worker": "One hidden layer with 64 tanh units from the factual 1345-D local observation; 16 code-specific action readouts. Deployment adds the selected readout minus the mean readout to parent logits.",
            "split": "Distinct map hashes; fixed world permutation independent of fit seed. 0=train, 1=validation, 2=test.",
            "clip_selection": "One uniform per-world start offset, nonoverlapping clips; terminal successors excluded.",
            "metrics": "Retrospective codes see realized outcomes. Held-out discrimination alone does not establish controllability.",
            "worlds": data.manifest, "clips_per_split": counts,
            "worker_updates_per_epoch": (counts["train"] + args.batch_size - 1) // args.batch_size,
            "action_frames_per_epoch": args.frames_per_clip * counts["train"],
            "stat_order": ["wood", "stone", "coal", "iron", "diamond", "sapling", "wood_pickaxe", "stone_pickaxe",
                           "iron_pickaxe", "wood_sword", "stone_sword", "iron_sword", "health", "food", "water", "energy",
                           "facing_left", "facing_right", "facing_up", "facing_down", "light", "sleeping"]}
        _write_json(out / "manifest.json", manifest)
        _write_json(out / "progress.json", {"stage": "fitting_encoder", "clips_per_split": counts})
        print(f"Worlds loaded in {time.monotonic()-start:.1f}s. Clip counts {counts}", flush=True)
        encoder = fit_encoder(data.features, data.groups[0], np.random.default_rng(args.seed),
                              args.kmeans_passes, args.kmeans_limit)
        _write_npz(out / "encoder.npz", encoder)
        codes = _all_codes(encoder, data.features)
        supports = {name: np.bincount(codes[i], minlength=N_CODES).tolist()
                    for name, i in zip(("train", "validation", "test"), data.groups)}
        _write_npz(out / "clip_codes.npz", {"episode": data.worlds, "start": data.times, "code": codes,
                                            "split": data.splits})
        effect_prediction = _effect_prediction(data, codes)
        per_code = _heldout_examples(data, codes, encoder, out)
        discovery = {"support": supports, "heldout_codes": per_code,
                     "normalized_effect_mse": effect_prediction, "examples": "example_clips.json"}
        _write_json(out / "discovery.json", discovery)
        _write_json(out / "progress.json", {"stage": "worker_training", "epoch": 0, "seconds":time.monotonic()-start})
        print(f"Codebook and diagnostics saved after {time.monotonic()-start:.1f}s", flush=True)
        history, reports = train_workers(data, codes, args, out, start)
        report = {"seconds": time.monotonic()-start, "worker_training": history,
                  "worker_evaluation": reports, **discovery}
        _write_json(out / "metrics.json", report)
        _write_json(out / "progress.json", {"stage": "complete", "seconds": report["seconds"]})
        print(f"Completed in {report['seconds']:.1f}s. Heldout worker scores {reports['test']}", flush=True)


if __name__ == "__main__":
    main()
