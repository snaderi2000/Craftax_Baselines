"""Whole recorded worlds with aligned local edits and public pre-action status."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from experiments.offline_transition_data import TransitionData, load_transitions


RUNS = Path(__file__).resolve().parents[1] / "concept_mapping/runs"
PREVIOUS = RUNS / "offline_transition_rules_v1"
FULL_EPISODE_ONE = RUNS / "observable_world_model_v2/full_14b_ep1.npz"
EPISODE_ONE_PREFIX = (RUNS / "sru_v3_xyt_14b_world_replays_seed271126"
                      / "diamond_analysis/episode_trace.npz")
STATUS_FIELDS = ("health", "food", "drink", "energy", "light_bin", "asleep")


@dataclass
class ReplayPanel(TransitionData):
    status: np.ndarray
    source: Path


def status_from_observations(observations):
    vitals = observations[:, 1335:1339].astype(np.float64) * 10
    light = observations[:, 1343]
    asleep = observations[:, 1344]
    counts = np.rint(vitals)
    if (not np.isfinite(vitals).all() or np.any(abs(vitals - counts) > 0.05)
            or np.any((counts < 0) | (counts > 9))):
        raise ValueError("Malformed observed health, food, drink or energy")
    if not (np.isfinite(light).all() and ((light >= 0) & (light <= 1)).all()):
        raise ValueError("Malformed observed light level")
    if not np.isin(asleep, [0, 1]).all():
        raise ValueError("Malformed observed sleep flag")
    # Fixed unit-interval bins avoid treating every point in the daylight cycle
    # as a separate threshold candidate. A light level of one is in bin nine.
    light_bin = np.minimum(9, np.floor(light * 10))
    return np.column_stack((counts, light_bin, asleep)).astype(np.int32)


def load_replay_panel(path):
    """Use displacement only to align targets; status always comes from time t."""
    source = Path(path)
    data = load_transitions(source)
    with np.load(source, allow_pickle=False) as trace:
        status = status_from_observations(trace["obs"][data.steps, :1345])
    data.diagnostics.update(
        source_name=source.name, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        status_fields=list(STATUS_FIELDS),
        status_encoding="public pre-action observation; vitals=round(10*x); "
                        "light_bin=min(9,floor(10*x)); asleep=0 or 1",
    )
    return ReplayPanel(**vars(data), status=status, source=source)


def load_replay_panels(ep1_path=FULL_EPISODE_ONE):
    """Load four disjoint reset keys. Select the original prefix explicitly if needed."""
    sources = {
        "14b_ep1": ep1_path,
        "14b_ep0": PREVIOUS / "independent_episode_00.npz",
        "5b_ep0": PREVIOUS / "cross_policy_5b_ep00.npz",
        "5b_ep1": PREVIOUS / "cross_policy_5b_ep01.npz",
    }
    return {name: load_replay_panel(path) for name, path in sources.items()}
