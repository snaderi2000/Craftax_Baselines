"""Run a saved Craftax array program without importing Craftax or its engine."""
import hashlib
import json
from pathlib import Path

import jax
from jax.extend import backend
import numpy as np


class SavedWorldProgram:
    """Run a single CPU StableHLO module with the named arrays in its manifest."""

    def __init__(self, directory, name="step"):
        directory = Path(directory)
        manifest = json.loads((directory / "manifest.json").read_text())
        if manifest["format"] != "craftax_stablehlo_v1":
            raise ValueError("Unknown world program format")
        self.signature = manifest["programs"][name]
        source = (directory / self.signature["file"]).read_bytes()
        if hashlib.sha256(source).hexdigest() != self.signature["sha256"]:
            raise ValueError(f"Unexpected contents of the {name} program")
        self.client = backend.get_backend("cpu")
        self.device = self.client.local_devices()[0]
        self.executable = self.client.compile(source)
        self.defaults = manifest["default_params"]

    def __call__(self, inputs):
        """Return named arrays. Default environment parameters may be omitted."""
        expected = self.signature["inputs"]
        unknown = set(inputs).difference(field["name"] for field in expected)
        if unknown:
            raise ValueError(f"Unexpected program inputs: {sorted(unknown)}")
        arguments = []
        for field in expected:
            name = field["name"]
            if name in inputs:
                value = np.asarray(inputs[name])
                # Accept Python scalars for convenience. Reject silent truncation
                # or precision changes when the caller supplies a typed array.
                if isinstance(inputs[name], (bool, int, float)):
                    value = np.asarray(inputs[name], dtype=field["dtype"])
            else:
                if name not in self.defaults:
                    raise ValueError(f"Missing program input {name}")
                value = np.asarray(self.defaults[name], dtype=field["dtype"])
            if value.shape != tuple(field["shape"]) or value.dtype != np.dtype(field["dtype"]):
                raise ValueError(f"{name} requires shape {field['shape']} and dtype {field['dtype']}")
            arguments.append(jax.device_put(value, self.device))
        outputs = self.executable.execute(arguments)
        return {field["name"]: value for field, value in zip(self.signature["outputs"], outputs, strict=True)}
