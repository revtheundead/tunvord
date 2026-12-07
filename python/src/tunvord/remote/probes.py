"""Captures the probe's training data and trains it on Modal CPUs, with the engine's own binary.

The engine's hidden states are the same bits on every x86-64 machine, so capturing there gives what
the laptop would. Upload the inputs once, then capture, then train (one container per layer):

    modal run python/src/tunvord/remote/probes.py::upload --engine build/gcc-release/src/cli/tunvord \\
        --model .cache/models/qwen3-0_6b-q8_0.gguf --data .cache/probe-data
    modal run python/src/tunvord/remote/probes.py::capture --run NAME --engine-version V --layers 8,14,20 --parts 12
    modal run python/src/tunvord/remote/probes.py::train --run NAME --layers 8,14,20 --windows 1,4,8,16 \\
        --decays 0.001,0.01 --parts 12 --out DIR
    modal run python/src/tunvord/remote/probes.py::score --probe P --inputs SPLIT.jsonl --data DIR \\
        --engine-version V --parts 8 --out SCORES.jsonl

Every function has a server-side timeout. Stop each app by its id afterwards and check it shows
stopped.
"""

import hashlib
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import modal

VOLUME_NAME = "tunvord-probes"
MOUNT = Path("/vol")
CORES = 4
MODEL = "qwen3-0_6b-q8_0"  # the first model, kept at the volume's root; others live under models/<name>/
# Modal's client is only partly typed at these calls, so they go through Any.
_from_registry: Any = modal.Image.from_registry  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
image: modal.Image = (
    _from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("libstdc++6")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install("safetensors==0.8.0", "numpy==2.5.5")
    .add_local_python_source("tunvord")
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(VOLUME_NAME, image=image)
VOLUMES: dict[Any, Any] = {str(MOUNT): volume}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def root(model: str) -> Path:
    """Where a model's engine, file, data and captures live on the volume."""
    return MOUNT if model == MODEL else MOUNT / "models" / model


def part_dir(run: str, role: str, part: int, model: str = MODEL) -> Path:
    return root(model) / "capture" / run / role / f"part-{part:02d}"


@app.function(cpu=CORES, memory=4096, timeout=60 * 60, volumes=VOLUMES)
def capture_part(
    run: str, role: str, part: int, of: int, layers: str, engine_version: str, pins: dict[str, str], model: str = MODEL
) -> dict[str, Any]:
    at = root(model)
    for name, digest in pins.items():
        if sha256(at / name) != digest:
            raise ValueError(f"{name} on the volume doesn't match its SHA-256")
    started = time.time()
    lines = (at / "data" / f"{role}.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
    out = part_dir(run, role, part, model)
    # `tunvord capture` writes the manifest last, so a part that has one finished, and a part
    # without one was cut short (Modal restarts a preempted container with the same input).
    done = out / "manifest.json"
    if done.exists():
        manifest = json.loads(done.read_text(encoding="utf-8"))
        tokens = sum(e["tokens"] for e in manifest["examples"])
        return {"role": role, "part": part, "tokens": tokens, "seconds": 0.0, "reused": True}
    if out.exists():
        shutil.rmtree(out)
    with tempfile.TemporaryDirectory() as scratch:
        mine = Path(scratch) / "in.jsonl"
        mine.write_text("".join(lines[part::of]), encoding="utf-8")
        # fmt: off
        subprocess.run(
            [at / "tunvord", "capture", "--model", at / "model.gguf", "--layers", layers,
             "--input", mine, "--output", out, "--threads", str(CORES), "--isa", "avx2",
             "--engine-version", engine_version],
            check=True,
        )
        # fmt: on
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    volume.commit()
    tokens = sum(e["tokens"] for e in manifest["examples"])
    return {"role": role, "part": part, "tokens": tokens, "seconds": time.time() - started}


@app.function(cpu=CORES, memory=4096, timeout=60 * 60, volumes=VOLUMES)
def score_part(
    probe: bytes,
    lines: str,
    engine_version: str,
    pins: dict[str, str],
    threads: int,
    options: list[str],
    model: str = MODEL,
) -> str:
    at = root(model)
    for name, digest in pins.items():
        if sha256(at / name) != digest:
            raise ValueError(f"{name} on the volume doesn't match its SHA-256")
    engine = next(at / name for name in pins if name != "model.gguf")
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        (work / "probe").write_bytes(probe)
        (work / f"{model}.gguf").symlink_to(at / "model.gguf")
        (work / "in.jsonl").write_text(lines, encoding="utf-8")
        # fmt: off
        subprocess.run(
            [engine, "score", "--model", work / f"{model}.gguf", "--probe", work / "probe",
             "--input", work / "in.jsonl", "--output", work / "out.jsonl", "--threads", str(threads), "--isa", "avx2",
             "--engine-version", engine_version, *options],
            check=True,
        )
        # fmt: on
        return (work / "out.jsonl").read_text(encoding="utf-8")


@app.function(cpu=CORES, memory=32 * 1024, timeout=3 * 60 * 60, volumes=VOLUMES)
def train_layer(
    run: str,
    layer: int,
    windows: str,
    decays: str,
    parts: int,
    epochs: int,
    seed: int,
    model: str = MODEL,
    base_model: str = "Qwen/Qwen3-0.6B",
) -> dict[str, bytes]:
    from tunvord.probes import train as trainer

    out = Path(tempfile.mkdtemp())
    runs = run.split(",")
    train_dirs = [str(part_dir(r, "train", p, model)) for r in runs for p in range(parts)]
    validation_dirs = [str(part_dir(r, "validation", p, model)) for r in runs for p in range(parts)]
    # fmt: off
    trainer.main(["--train", *train_dirs, "--validation", *validation_dirs, "--out", str(out),
                  "--layers", str(layer), "--windows", windows, "--decays", decays,
                  "--epochs", str(epochs), "--seed", str(seed), "--base-model", base_model])
    # fmt: on
    return {p.name: p.read_bytes() for p in out.iterdir()}


@app.local_entrypoint()
def upload(engine: str, model: str, data: str, name: str = MODEL) -> None:
    """`name` is the model's name; a model other than the first goes under models/<name>/."""
    print(f"app id: {app.app_id}")
    pins = {"tunvord": sha256(Path(engine)), "model.gguf": sha256(Path(model))}
    at = "/" + str(root(name).relative_to(MOUNT)) + "/" if name != MODEL else "/"
    with volume.batch_upload(force=True) as upload_batch:
        batch: Any = upload_batch
        batch.put_file(engine, f"{at}tunvord")
        batch.put_file(model, f"{at}model.gguf")
        for role in ("train", "validation"):
            path = Path(data) / f"{role}.jsonl"
            batch.put_file(str(path), f"{at}data/{role}.jsonl")
            pins[f"data/{role}.jsonl"] = sha256(path)
        Path(data, "pins.json").write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
        batch.put_file(str(Path(data, "pins.json")), f"{at}pins.json")
    print(json.dumps(pins, indent=2))


@app.local_entrypoint()
def capture(run: str, data: str, engine_version: str, layers: str, parts: int, name: str = MODEL) -> None:
    print(f"app id: {app.app_id}")
    pins = json.loads(Path(data, "pins.json").read_text(encoding="utf-8"))
    jobs = [
        (run, role, part, parts, layers, engine_version, pins, name)
        for role in ("train", "validation")
        for part in range(parts)
    ]
    results: list[dict[str, Any]] = list(capture_part.starmap(jobs))
    print(json.dumps(results, indent=1))
    print(f"{sum(r['tokens'] for r in results)} tokens, {sum(r['seconds'] for r in results):.0f} s")


@app.local_entrypoint()
def score(
    probe: str,
    inputs: str,
    data: str,
    engine_version: str,
    parts: int,
    out: str,
    engine: str = "",
    threads: int = CORES,
    options: str = "",
    name: str = MODEL,
) -> None:
    """The score file `tunvord score` would write for `inputs`, its lines in the same order.

    `engine` is a binary to use instead of the uploaded one, `options` further arguments for it.
    """
    print(f"app id: {app.app_id}")
    pins = json.loads(Path(data, "pins.json").read_text(encoding="utf-8"))
    pins = {name: pins[name] for name in ("tunvord", "model.gguf")}
    if engine:
        digest = sha256(Path(engine))
        with volume.batch_upload(force=True) as upload_batch:
            batch: Any = upload_batch
            prefix = "" if name == MODEL else f"/models/{name}"
            batch.put_file(engine, f"{prefix}/engines/{digest}")
        del pins["tunvord"]
        pins[f"engines/{digest}"] = digest
    lines = Path(inputs).read_text(encoding="utf-8").splitlines(keepends=True)
    content = Path(probe).read_bytes()
    jobs = [
        (content, "".join(lines[part::parts]), engine_version, pins, threads, options.split(), name)
        for part in range(parts)
    ]
    results: list[list[str]] = [r.splitlines(keepends=True) for r in score_part.starmap(jobs)]
    if len({r[0] for r in results}) != 1:
        raise ValueError("the parts' metadata differ")
    merged = [results[i % parts][1 + i // parts] for i in range(len(lines))]
    Path(out).write_text(results[0][0] + "".join(merged), encoding="utf-8")


@app.local_entrypoint()
def train(
    run: str,
    layers: str,
    windows: str,
    decays: str,
    parts: int,
    out: str,
    epochs: int = 30,
    seed: int = 0,
    name: str = MODEL,
    base_model: str = "",
) -> None:
    """`--run` may name several captures, separated by commas; they train together. `--base-model`
    is the name the probe files carry (`Qwen/Qwen3-1.7B`); it is required for any model but the first."""
    if not base_model:
        if name != MODEL:
            raise SystemExit("--base-model is required with --name")
        base_model = "Qwen/Qwen3-0.6B"
    print(f"app id: {app.app_id}")
    chosen = [int(v) for v in layers.split(",")]
    jobs = [(run, layer, windows, decays, parts, epochs, seed, name, base_model) for layer in chosen]
    for layer, files in zip(chosen, train_layer.starmap(jobs), strict=True):
        directory = Path(out) / f"layer{layer}"
        directory.mkdir(parents=True, exist_ok=True)
        for name, content in files.items():
            (directory / name).write_bytes(content)
