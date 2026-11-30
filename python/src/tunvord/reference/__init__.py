"""The Hugging Face reference harness: token ids and fp32 logits from transformers on CPU,
written to files the engine's correctness tests compare against.

This module holds the light helpers (pins, hashing, prompts) and imports no torch. The run
itself is `python -m tunvord.reference`, which needs the `reference` extra.
"""

import hashlib
import json
import tomllib
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path


@dataclass(frozen=True)
class PinnedFile:
    name: str
    size: int
    sha256: str


@dataclass(frozen=True)
class ReferenceModel:
    key: str
    repo: str
    revision: str
    files: tuple[PinnedFile, ...]


def load_model(models_toml: Path, key: str) -> ReferenceModel:
    """The [reference.<key>] entry of models.toml."""
    data = tomllib.loads(models_toml.read_text(encoding="utf-8"))
    try:
        entry = data["reference"][key]
    except KeyError:
        known = ", ".join(sorted(data.get("reference", {})))
        raise SystemExit(f"no [reference.{key}] in {models_toml}; known: {known}") from None
    pinned = tuple(
        PinnedFile(name, int(spec["size"]), str(spec["sha256"])) for name, spec in sorted(entry["files"].items())
    )
    return ReferenceModel(key, str(entry["repo"]), str(entry["revision"]), pinned)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check_file(path: Path, pin: PinnedFile) -> None:
    """Raises SystemExit with what differs if path doesn't match its pin."""
    size = path.stat().st_size
    if size != pin.size:
        raise SystemExit(f"{path}: size {size}, pinned {pin.size}")
    found = sha256_file(path)
    if found != pin.sha256:
        raise SystemExit(f"{path}: sha256 {found}, pinned {pin.sha256}")


def load_prompts() -> list[str]:
    data = json.loads(files("tunvord.reference").joinpath("prompts.json").read_text(encoding="utf-8"))
    return [str(p) for p in data["prompts"]]


def prompts_sha256(prompts: list[str]) -> str:
    return hashlib.sha256(json.dumps(prompts, ensure_ascii=False).encode()).hexdigest()
