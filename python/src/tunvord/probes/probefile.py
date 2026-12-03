"""Writing and reading the probe file: safetensors with the manifest as JSON in its metadata."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import safetensors
import safetensors.numpy

KEY = "tunvord.probe"
SCHEMA_VERSION = 1

type Floats = np.ndarray[Any, np.dtype[np.float32]]


@dataclass(frozen=True)
class Probe:
    name: str
    layer: int
    window: int
    skip: int
    pooling: str  # "window_max" or "last_token"
    base_model: str
    weights: Floats
    bias: float
    training: dict[str, Any] | None = None
    calibration: dict[str, Any] | None = None

    @property
    def scorer_sha256(self) -> str:
        """Names the scorer: everything that decides a score, and nothing that doesn't."""
        fields = [self.layer, self.window, self.skip, self.pooling]
        digest = hashlib.sha256(json.dumps(fields).encode())
        digest.update(np.asarray(self.weights, dtype="<f4").tobytes())
        digest.update(np.asarray([self.bias], dtype="<f4").tobytes())
        return digest.hexdigest()

    def save(self, path: Path) -> None:
        manifest = {
            "schema_version": SCHEMA_VERSION,
            "name": self.name,
            "layer": self.layer,
            "window": self.window,
            "skip": self.skip,
            "pooling": self.pooling,
            "base_model": self.base_model,
            "scorer_sha256": self.scorer_sha256,
            "training": self.training,
            "calibration": self.calibration,
        }
        tensors = {
            "weights": np.ascontiguousarray(self.weights, dtype=np.float32),
            "bias": np.asarray([self.bias], dtype=np.float32),
        }
        cast("Any", safetensors.numpy).save_file(tensors, path, metadata={KEY: json.dumps(manifest)})

    @staticmethod
    def load(path: Path) -> "Probe":
        with cast("Any", safetensors).safe_open(path, framework="numpy") as file:
            manifest = json.loads(file.metadata()[KEY])
            probe = Probe(
                name=manifest["name"],
                layer=manifest["layer"],
                window=manifest["window"],
                skip=manifest["skip"],
                pooling=manifest["pooling"],
                base_model=manifest["base_model"],
                weights=file.get_tensor("weights"),
                bias=float(file.get_tensor("bias")[0]),
                training=manifest["training"],
                calibration=manifest["calibration"],
            )
        if manifest["schema_version"] != SCHEMA_VERSION:
            raise ValueError(f"{path}: schema_version {manifest['schema_version']} isn't {SCHEMA_VERSION}")
        if probe.scorer_sha256 != manifest["scorer_sha256"]:
            raise ValueError(f"{path}: the weights don't match scorer_sha256")
        return probe
