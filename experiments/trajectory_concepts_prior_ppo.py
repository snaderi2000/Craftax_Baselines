"""Train the factual 20-step PPO manager with a frozen, state-dependent command prior."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

import jax
import jax.numpy as jnp

from experiments import trajectory_concepts_ppo as base
from experiments.trajectory_concepts_prior import command_prior_log_probs, load_prior

N_CODES = 16


def conditioned_logits(logits, command_log_prior):
    """Keep total command versus parent probability; tilt only the 16 command logits."""
    commands = logits[..., :N_CODES]
    tilted = commands + command_log_prior
    adjusted = (tilted - jax.nn.logsumexp(tilted, axis=-1, keepdims=True)
                + jax.nn.logsumexp(commands, axis=-1, keepdims=True))
    return jnp.concatenate((adjusted, logits[..., N_CODES:]), axis=-1)


class PriorHead:
    def __init__(self, width):
        self.base = base.Head(width)

    def init(self, key, example):
        # The shared training and confirmation routines both initialize with the
        # original feature shape. Extra prior entries enter only the action decoder.
        return self.base.init(key, example)

    def apply(self, params, features):
        raw, value = self.base.apply(params, features[..., :-N_CODES])
        return conditioned_logits(raw, features[..., -N_CODES:]), value


def adapted_trainer(prior_path, strength):
    """Bind the two adapters to a private copy of the unchanged primary training driver.

    This shares the simulator, RNG streams, PPO/batch math, checkpoint handling,
    and evaluation code. The already-imported base module remains unmodified.
    """
    prior = load_prior(prior_path)

    class PriorTrail(base.FrozenTrail):
        def policy(self, weights, obs, hidden, reset):
            next_hidden, logits, features = super().policy(weights, obs, hidden, reset)
            code_logp = command_prior_log_probs(prior, obs, strength)
            # The same immutable, observation-only offsets travel in Transition.features
            # through collection, minibatch replay and frozen evaluation.
            return next_hidden, logits, jnp.concatenate((features, code_logp), axis=-1)

    name = "experiments._trajectory_registered_prior_driver"
    spec = importlib.util.spec_from_file_location(name, base.__file__)
    driver = importlib.util.module_from_spec(spec)
    previous = sys.modules.get(name)
    sys.modules[name] = driver
    try:
        spec.loader.exec_module(driver)
    finally:
        if previous is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = previous
    driver.FrozenTrail = PriorTrail
    driver.Head = PriorHead
    return driver


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepared_config(args):
    out = args.out.resolve()
    preset = json.loads(args.config.read_text())
    prior = args.prior.resolve()
    if not (prior.parent/"metrics.json").is_file():
        raise ValueError("Prior must have a completed held-out report")
    metrics = json.loads((prior.parent/"metrics.json").read_text())
    worker = args.worker.resolve()
    if metrics.get("encoder_sha256") != digest(worker.parent/"encoder.npz"):
        raise ValueError("State prior and trajectory worker use different codebooks")
    if worker.name != "worker.npz":
        raise ValueError("This registered treatment uses the factual worker")
    primary = Path(preset["online"]["world_seeds_file"]).resolve().parent
    if out == primary or (out.parent == primary and out.name in
            {"parent", "offline", "commands", *(f"{a}_{s}" for a in ("concept","shuffled","flat") for s in preset["seeds"])}):
        raise ValueError("Prior treatment must use a separate output directory")
    setting = {"method":"conditional prior mixed with uniform, separate unchanged parent command mass",
               "strength":args.prior_strength, "prior_path":str(prior), "prior_sha256":digest(prior),
               "worker_sha256":digest(worker), "implementation_sha256":digest(Path(__file__)),
               "base_driver_sha256":digest(Path(base.__file__)), "calibration_temperature":metrics["temperature"]}
    raw = {**preset,"online":{**preset["online"], "trajectory_command_prior":setting}}
    path = out/"prior_config.json"
    if path.exists():
        if json.loads(path.read_text()) != raw:
            raise ValueError("Prior configuration or provenance conflicts with this output directory")
    else:
        if any((out/k).exists() for k in ("latest.json","run.json","evaluation")):
            raise ValueError("A policy/checkpoint already exists without matching prior provenance")
        base.write_json(path, raw)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--worker",type=Path,required=True)
    p.add_argument("--prior",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seed",type=int,default=71)
    p.add_argument("--prior-strength",type=float,default=.25)
    p.add_argument("--mode",choices=("smoke","train","eval"),default="train")
    args = p.parse_args()
    if not math.isfinite(args.prior_strength) or not 0 <= args.prior_strength <= 1:
        p.error("Prior strength must lie in [0,1]")
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        args.config = prepared_config(args)
        args.flat = False
        driver = adapted_trainer(args.prior.resolve(), args.prior_strength)
        driver.run(args)


if __name__ == "__main__":
    main()
