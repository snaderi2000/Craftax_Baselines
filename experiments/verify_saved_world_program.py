"""Verify saved StableHLO programs in a separate process with engine imports blocked."""
import argparse
from collections import Counter
import importlib.abc
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.stablehlo_world_program import SavedWorldProgram


class BlockEngine(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] == "craftax":
            raise ImportError("Craftax imports are blocked during standalone verification")
        return None


def compare(case, observed, expected):
    if observed.keys() != expected.keys():
        raise AssertionError(f"Different output fields in {case}")
    for name, want in expected.items():
        got = np.asarray(observed[name])
        if got.shape != want.shape or got.dtype != want.dtype or got.tobytes() != want.tobytes():
            raise AssertionError(f"Byte mismatch in {case}, field {name}")


def main(directory):
    if any(name.split(".")[0] == "craftax" for name in sys.modules):
        raise RuntimeError("Start this check in a fresh Python process")
    sys.meta_path.insert(0, BlockEngine())
    manifest = json.loads((directory / "manifest.json").read_text())
    programs = {name: SavedWorldProgram(directory, name) for name in manifest["programs"]}
    examples = {}
    output_fields = Counter()
    for case, target in manifest["examples"].items():
        with np.load(directory / "examples" / f"{case}.npz") as data:
            given = {n[3:]: data[n] for n in data.files if n.startswith("in/")}
            expected = {n[4:]: data[n] for n in data.files if n.startswith("out/")}
        output = programs[target](given)
        compare(case, output, expected)
        examples[case] = (given, output, expected)
        output_fields[target] += len(output)

    # Compose two standalone programs. No saved reference state is fed to step.
    start = examples["reset_new_world"][1]
    given, _, expected = examples["regular_step"]
    args = {n: v for n, v in start.items() if n.startswith("state.")}
    args.update(key=given["key"], action=given["action"])
    compare("standalone reset then step", programs["step"](args), expected)
    raw = examples["terminal_step"][1]
    auto = examples["auto_terminal_step"][1]
    assert bool(raw["done"]) and bool(auto["done"])
    assert int(raw["state.timestep"]) == 1 and int(auto["state.timestep"]) == 0
    assert not np.array_equal(raw["state.map"], auto["state.map"])
    assert not bool(examples["auto_regular_step"][1]["done"])
    summary = dict(engine_imports_blocked=True, ran=list(examples), bitwise_output_leaves=output_fields,
                   reset_into_step_matches=True, terminal_raw_timestep=int(raw["state.timestep"]),
                   terminal_auto_reset_timestep=int(auto["state.timestep"]))
    (directory.parent / "standalone_verification.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path,
                        default=ROOT / "concept_mapping/runs/full_world_transition_program_v1/programs")
    main(parser.parse_args().directory)
