"""Build three complete Classic programs and a small set of engine reference cases."""
import argparse
from collections import Counter
import dataclasses
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
import jax
import jax.numpy as jnp
from jaxlib.mlir import ir
import numpy as np
from craftax.craftax_classic.envs.craftax_symbolic_env import (
    CraftaxClassicSymbolicEnv, CraftaxClassicSymbolicEnvNoAutoReset,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.craftax_transition_program import ClassicTransitionProgram

OUTPUT = ROOT / "concept_mapping/runs/full_world_transition_program_v1/programs"


def named_leaves(names, trees):
    for name, tree in zip(names, trees, strict=True):
        leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
        for path, value in leaves:
            parts = []
            for key in path:
                if isinstance(key, jax.tree_util.GetAttrKey):
                    parts.append(key.name)
                elif isinstance(key, jax.tree_util.DictKey):
                    parts.append(str(key.key))
                else:
                    parts.append(str(key.idx))
            yield ".".join([name, *parts]), value


def signature(names, trees):
    result = []
    for name, value in named_leaves(names, trees):
        aval = jax.core.get_aval(value)
        result.append(dict(name=name, shape=list(aval.shape), dtype=str(aval.dtype)))
    return result


def inspect_language(module):
    """Inventory actual instructions and require every callee to have a local body."""
    ops = Counter()
    definitions, calls = set(), set()
    pending = [module.operation]
    while pending:
        op = pending.pop()
        ops[op.name] += 1
        if op.name == "func.func":
            if not any(len(region.blocks) for region in op.regions):
                raise ValueError("Program contains an external function declaration")
            definitions.add(ir.StringAttr(op.attributes["sym_name"]).value)
        elif op.name == "func.call":
            calls.add(ir.FlatSymbolRefAttr(op.attributes["callee"]).value)
        elif op.name not in {"builtin.module", "func.return"}:
            if not op.name.startswith("stablehlo.") or op.name == "stablehlo.custom_call":
                raise ValueError(f"Operation outside the portable language: {op.name}")
        for region in op.regions:
            for block in region.blocks:
                pending.extend(child.operation for child in block.operations)
    if calls.difference(definitions) or "main" not in definitions:
        raise ValueError("Program entry or callee missing")
    return dict(operation_counts=dict(sorted(ops.items())), functions=len(definitions),
                unresolved_calls=sorted(calls.difference(definitions)))


def export_program(out, name, fn, args, input_names, output_names):
    program = ClassicTransitionProgram.from_function(fn, *args)
    lowered = jax.jit(program.run, keep_unused=True).lower(*args)
    source = lowered.as_text()
    language = inspect_language(lowered.compiler_ir(dialect="stablehlo"))
    file = out / f"{name}.mlir"
    file.write_text(source)
    return dict(file=file.name, sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                inputs=signature(input_names, args),
                outputs=signature(output_names, jax.eval_shape(fn, *args)),
                language=language,
                jaxpr=program.inventory())


def write_reference(directory, name, input_names, output_names, fn, args):
    inputs = {f"in/{key}": np.asarray(value, dtype=jax.core.get_aval(value).dtype)
              for key, value in named_leaves(input_names, args)}
    actual = jax.jit(fn)(*args)
    outputs = {f"out/{key}": np.asarray(value) for key, value in named_leaves(output_names, actual)}
    np.savez_compressed(directory / f"{name}.npz", **inputs, **outputs)


def main(out):
    out.mkdir(parents=True, exist_ok=True)
    refs = out / "examples"
    refs.mkdir(exist_ok=True)
    env = CraftaxClassicSymbolicEnvNoAutoReset()
    auto = CraftaxClassicSymbolicEnv()
    params = env.default_params
    key = jax.random.PRNGKey(84103)
    _, state = env.reset(jax.random.PRNGKey(84102), params)
    args = (key, state, jnp.int32(0), params)
    reset_inputs = ("key", "params")
    reset_outputs = ("observation", "state")
    step_inputs = ("key", "state", "action", "params")
    step_outputs = ("observation", "state", "reward", "done", "info")
    specs = {
        "step": (env.step_env, args, step_inputs, step_outputs),
        "reset": (env.reset_env, (key, params), reset_inputs, reset_outputs),
        "auto_step": (auto.step, args, step_inputs, step_outputs),
    }
    records = {}
    for name, (fn, inputs, in_names, out_names) in specs.items():
        records[name] = export_program(out, name, fn, inputs, in_names, out_names)
        print(f"Saved {name} program", flush=True)
    vocabulary = sorted(set().union(*(entry["language"]["operation_counts"] for entry in records.values())))
    manifest = dict(format="craftax_stablehlo_v1", env="Craftax-Classic-Symbolic-v1",
                    backend=jax.default_backend(), versions={name: metadata.version(name) for name in
                                                               ("jax", "jaxlib", "craftax", "flax")},
                    static_params=dataclasses.asdict(env.static_env_params),
                    default_params={name: np.asarray(value).item()
                                    for name, value in named_leaves(("params",), (params,))},
                    language=dict(operations=vocabulary,
                                  types_and_attributes="Standard MLIR and StableHLO tensor types, constants, and attributes as used in the three reference programs.",
                                  composition="Typed SSA values, local function definitions and calls, nested regions."),
                    programs=records)
    # Generate references separately, using the public engine entry points.
    _, fresh = env.reset(jax.random.PRNGKey(84105), params)
    new_key = jax.random.PRNGKey(84106)
    regular = (new_key, fresh, jnp.int32(5), params)
    short = params.replace(max_timesteps=1)
    ending = (new_key, fresh, jnp.int32(5), short)
    cases = {"reset_new_world": ("reset", env.reset, (jax.random.PRNGKey(84105), params)),
             "regular_step": ("step", env.step, regular),
             "terminal_step": ("step", env.step, ending),
             "auto_regular_step": ("auto_step", auto.step, regular),
             "auto_terminal_step": ("auto_step", auto.step, ending)}
    for name, (target, fn, sample) in cases.items():
        _, _, input_names, output_names = specs[target]
        write_reference(refs, name, input_names, output_names, fn, sample)
    manifest["examples"] = {name: target for name, (target, _, _) in cases.items()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args().output)
