"""Predict the older behavior policy's retrospective 20-step code from its starting observation.

Inputs at inference are the current 1345 local features. The training labels and
world split come from trajectory_concepts_offline; no future frame enters the predictor.
"""
import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.trajectory_concepts_offline import GRID, OBS, N_CODES, STATS, HORIZON
from experiments.trajectory_concepts_offline import _batches, _decode_frames, _write_json, _write_npz


def load_prior(path):
    import jax.numpy as jnp

    with np.load(path, allow_pickle=False) as archive:
        shapes = {"obs_w": (OBS, 64), "obs_b": (64,), "code_w": (64, N_CODES),
                  "code_b": (N_CODES,), "temperature": ()}
        params = {}
        for key, shape in shapes.items():
            array = archive[key]
            if array.shape != shape or array.dtype != np.float32 or not np.isfinite(array).all():
                raise ValueError(f"Invalid prior parameter {key}: {array.shape}, {array.dtype}")
            if key == "temperature" and array <= 0:
                raise ValueError("Temperature must be positive")
            params[key] = jnp.asarray(array)
    return params


def _logits(params, obs):
    import jax.numpy as jnp

    hidden = jnp.tanh(obs[..., :OBS] @ params["obs_w"] + params["obs_b"])
    return hidden @ params["code_w"] + params["code_b"]


def command_prior_log_probs(params, obs, strength=1.0):
    """Distribution over 16 codes, conditional on having chosen to issue a command.

    strength weights the fitted prior against a uniform distribution. The caller
    is responsible for any separate null or SRU-only choice.
    """
    import jax
    import jax.numpy as jnp

    strength = jnp.clip(jnp.asarray(strength), 0., 1.)
    logp = jax.nn.log_softmax(_logits(params, obs) / params["temperature"])
    return jnp.logaddexp(jnp.log(strength)[..., None] + logp,
                         jnp.log1p(-strength)[..., None] - jnp.log(float(N_CODES)))


def _load_data(offline):
    manifest = json.loads((offline / "manifest.json").read_text())
    source = Path(manifest["args"]["archive"])
    by_world = {w["episode"]: w for w in manifest["worlds"]}
    with (source / "episodes.csv").open() as stream:
        records = {int(row["episode"]): row for row in csv.DictReader(stream)}
    with np.load(offline / "clip_codes.npz", allow_pickle=False) as clip:
        world, tick, code, split = (clip[k] for k in ("episode", "start", "code", "split"))
    if manifest["codes"] != N_CODES or manifest["clip_length"] != HORIZON:
        raise ValueError("Unsupported codebook or clip horizon")
    if (len({w["map"] for w in by_world.values()}) != len(by_world)
            or not (len(world) == len(tick) == len(code) == len(split))
            or not np.isin(code, np.arange(N_CODES)).all()):
        raise ValueError("Invalid code archive or split")
    bits = np.empty((len(world), (GRID+7)//8), np.uint8)
    stats = np.empty((len(world), STATS), np.float32)
    # Group by world once, so loading cost scales linearly with the number of clips.
    order = np.argsort(world, kind="stable")
    groups = np.split(order, np.flatnonzero(np.diff(world[order]))+1)
    for ids in groups:
        episode = int(world[ids[0]])
        meta, row = by_world[episode], records[episode]
        if (row["initial_map_sha256"] != meta["map"] or not (split[ids] == meta["split"]).all()
                or len(ids) != meta["clips"]):
            raise ValueError(f"World identity/split mismatch for {episode}")
        expected_ticks = np.arange(meta["first_clip"], int(row["length"])-HORIZON, HORIZON)
        if not np.array_equal(tick[ids], expected_ticks):
            raise ValueError(f"Unexpected or terminal-crossing clip starts in {episode}")
        with np.load(source / row["file"], allow_pickle=False) as ep:
            bits[ids] = ep["local_bits"][tick[ids]]
            stats[ids] = ep["local_stats"][tick[ids]]
    return bits, stats, code.astype(np.int32), split, world


def _train(bits, stats, labels, split, args):
    import jax
    import jax.numpy as jnp
    from jax.example_libraries import optimizers

    rng = np.random.default_rng(args.seed)
    p = {"obs_w": rng.normal(0., 1/np.sqrt(OBS), (OBS, 64)).astype(np.float32),
         "obs_b": np.zeros(64, np.float32), "code_w": rng.normal(0., 1/8, (64,N_CODES)).astype(np.float32),
         "code_b": np.zeros(N_CODES, np.float32)}
    init, update, get = optimizers.adam(args.lr)
    opt = init(p)

    @jax.jit
    def train(step, opt, packed, local, target, valid):
        obs = _decode_frames(packed, local)
        def objective(params):
            logp = jax.nn.log_softmax(_logits(params, obs))
            losses = -jnp.take_along_axis(logp, target[:,None], axis=-1)[:,0]
            return (losses * valid).sum() / valid.sum()
        nll, grad = jax.value_and_grad(objective)(get(opt))
        return update(step, grad, opt), nll

    @jax.jit
    def predict(params, packed, local):
        return _logits(params, _decode_frames(packed, local))

    train_ids = np.flatnonzero(split == 0)
    history = []
    step = 0
    for epoch in range(args.epochs):
        total = 0.
        for ids, count in _batches(rng.permutation(train_ids), args.batch_size):
            opt, nll = train(step, opt, bits[ids], stats[ids], labels[ids],
                             (np.arange(len(ids)) < count).astype(np.float32))
            total += count * nll
            step += 1
        row = {"epoch": epoch+1, "train_nll":float(total/len(train_ids))}
        print(json.dumps(row), flush=True)
        history.append(row)
        _write_json(args.out / "progress.json", {"stage": "training", **row})
    params = get(opt)
    logits = {}
    for s in (1, 2):
        chunks = [np.asarray(predict(params, bits[ids], stats[ids]))[:count]
                  for ids, count in _batches(np.flatnonzero(split == s), args.batch_size)]
        logits[s] = np.concatenate(chunks)
    return {k:np.asarray(v) for k,v in params.items()}, logits, history


def _probs(logits, temperature):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    weights = np.exp(shifted / temperature)
    return weights / weights.sum(axis=-1, keepdims=True)


def _score(prob, labels):
    prob = np.broadcast_to(prob, (len(labels), N_CODES))
    predictions = prob.argmax(-1)
    correct = predictions == labels
    confidence = prob.max(-1)
    ece = 0.
    for bucket in range(10):
        chosen = (np.minimum((confidence*10).astype(int),9) == bucket)
        if chosen.any():
            ece += chosen.mean()*abs(confidence[chosen].mean()-correct[chosen].mean())
    target = prob[np.arange(len(labels)), labels]
    return {"action_code_logloss": float(-np.log(np.maximum(target, 1e-30)).mean()),
            "code_accuracy": float(correct.mean()), "calibration_error_10_bins": float(ece),
            "brier":float((np.square(prob).sum(1)-2*target+1).mean())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu","gpu"), default="cpu")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=71)
    args = parser.parse_args()
    if min(args.batch_size,args.epochs,args.lr) <= 0:
        parser.error("Positive epochs, batch size and learning rate are required")
    if args.offline_dir.resolve() == args.out.resolve():
        parser.error("Prior output must be separate from the offline workers")
    import jax
    jax.config.update("jax_platforms", "cpu" if args.device == "cpu" else "cuda")
    if jax.default_backend() != args.device:
        raise RuntimeError(f"Requested {args.device}, got {jax.default_backend()}")
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".lock").open("a") as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (args.out/"prior.npz").exists() or (args.out/"metrics.json").exists():
            raise FileExistsError(f"Prior already exported to {args.out}")
        _write_json(args.out / "progress.json", {"stage":"loading_clip_starts"})
        bits, stats, labels, split, world = _load_data(args.offline_dir)
        params, logits, history = _train(bits, stats, labels, split, args)
        val_y = labels[split==1]
        temp_candidates = (0.5, 0.75, 1., 1.25, 1.5, 2., 3., 4.)
        temperature = min(temp_candidates, key=lambda t: _score(_probs(logits[1],t),val_y)["action_code_logloss"])
        params["temperature"] = np.array(temperature,dtype=np.float32)
        counts = np.bincount(labels[split==0], minlength=N_CODES) + 1
        marginal = counts / counts.sum()
        metrics = {}
        for s, name in ((1,"validation"),(2,"test")):
            target = labels[split==s]
            p = _probs(logits[s], temperature)
            metrics[name] = {"clips":len(target), "worlds":len(np.unique(world[split==s])),
                            "calibrated_prior":_score(p,target),
                            "mixed_25_percent":_score(.25*p+.75/N_CODES,target),
                            "train_marginal":_score(marginal,target),
                            "uncalibrated_prior":_score(_probs(logits[s], 1.),target)}
        report = {"source": str(args.offline_dir.resolve()), "encoder_sha256":hashlib.sha256(
                  (args.offline_dir/"encoder.npz").read_bytes()).hexdigest(), "epochs":history, "temperature":temperature,
                  "deployment": "Conditional distribution over codes among commands; the null parent gate is external.",
                  "inputs": "Factual current 1345-D local observation at the start of each archived 20-step clip.",
                  "interpretation": "Predicts which code occurred under historical behavior. Test logloss does not establish higher game return.",
                  "seed":args.seed, "batch_size":args.batch_size, "lr":args.lr, "scores":metrics}
        _write_npz(args.out/"prior.npz",params)
        _write_json(args.out/"metrics.json",report)
        _write_json(args.out/"progress.json",{"stage":"complete"})
        print(json.dumps(metrics["test"]),flush=True)


if __name__ == "__main__":
    main()
