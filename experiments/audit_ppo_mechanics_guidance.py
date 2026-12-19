"""Check actor integration and measure recommendation frequency on archived play."""
import json
import os
from pathlib import Path
import sys
from collections import Counter

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.audit_early_action_effects import load_arm
from models.ppo_mechanics_guidance import mechanics_proposal
from ppo_rnn_og import ActorCriticRNN, initialize_recurrent_carry

RUNS = ROOT / "concept_mapping/runs"
BASELINE = RUNS / "early_action_effects_100m/seed50/control/gru"
STUDY = RUNS / "mechanics_oracle_100m"


def actor_check(observations):
    cfg, weights, _ = load_arm(BASELINE, "control")
    obs = jnp.asarray(observations[:16])[:, None]
    done = jnp.zeros(obs.shape[:2], bool).at[8].set(True)
    carry = initialize_recurrent_carry(1, cfg)
    original = ActorCriticRNN(17, cfg)
    reference_carry, reference, reference_values = original.apply(weights, carry, (obs, done))
    errors = {}
    for mode in ("none", "correct", "shuffled"):
        policy = ActorCriticRNN(17, dict(cfg, MECHANICS_GUIDANCE=mode))
        seq_carry, seq, values = policy.apply(weights, carry, (obs, done))
        proposed = mechanics_proposal(obs, mode)
        expected = jax.nn.log_softmax(reference.logits + 1.5 * proposed)
        np.testing.assert_allclose(seq.logits, expected, atol=3e-5)
        np.testing.assert_array_equal(seq_carry, reference_carry)
        np.testing.assert_array_equal(values, reference_values)

        def one(hidden, inputs):
            observation, reset = inputs
            next_hidden, pi, _ = policy.apply(weights, hidden, (observation[None], reset[None]))
            return next_hidden, pi.logits[0]

        final, rollout = jax.lax.scan(one, carry, (obs, done))
        np.testing.assert_allclose(rollout, seq.logits, atol=3e-5)
        np.testing.assert_allclose(final, seq_carry, atol=3e-5)
        errors[mode] = dict(max_sequence_rollout_log_probability_error=float(abs(rollout-seq.logits).max()),
                            max_expected_log_probability_error=float(abs(expected-seq.logits).max()))
    return errors


def main():
    archive = RUNS / "observable_world_model_v2"
    paths = sorted(archive.glob("*_replays/seed_*.npz"))
    if not paths:
        raise FileNotFoundError("Expected archived public trajectories")

    @jax.jit
    def propose(obs):
        return mechanics_proposal(obs, "correct"), mechanics_proposal(obs, "shuffled")

    aggregate = Counter()
    counts = {mode: Counter() for mode in ("correct", "shuffled")}
    for path in paths:
        with np.load(path) as data:
            obs = data["obs"][:-1]
            chosen = data["act"]
        for i in range(0, len(chosen), 128):
            batch = obs[i:i+128]
            padded = np.pad(batch, ((0, 128-len(batch)), (0, 0)), mode="edge")
            pair = []
            for mode, values in zip(counts, propose(padded), strict=True):
                values = np.asarray(values[:len(batch)])
                assert np.isin(values, [0, 1]).all() and (values.sum(-1) <= 1).all()
                ids = np.where(values.any(-1), values.argmax(-1), -1)
                counts[mode].update(map(int, ids))
                pair.append(ids)
            left, right = pair
            aggregate.update(rows=len(batch), distinct_proposals=int((left != right).sum()),
                             both_recommend=int(((left >= 0) & (right >= 0)).sum()),
                             different_actions_both_recommend=int(((left >= 0) & (right >= 0) & (left != right)).sum()))
    with np.load(paths[0]) as first:
        actor = actor_check(first["obs"])
    result = dict(worlds=len(paths), aggregate=aggregate, proposals_by_action=counts,
                  actor_parity=actor, source="Two earlier reserve panels collected by a frozen 100M plain PPO agent")
    STUDY.mkdir(exist_ok=True, parents=True)
    (STUDY / "guidance_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
