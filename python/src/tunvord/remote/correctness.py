"""The full correctness check on Modal CPUs: the engine's F32 compute on BF16 weights against
transformers' fp32 on the same weights, over the 200 x 128-token text set.

Upload the inputs once (they stay on the volume between runs):

    uv run --no-sync modal run python/src/tunvord/remote/correctness.py::upload \\
        --engine build/gcc-release/tests/teacher_forced

Check what is on the volume without uploading:

    uv run --no-sync modal run python/src/tunvord/remote/correctness.py::verify_inputs --engine-sha256 <sha256>

Run the check, seeded from the commit that fixed its bars:

    uv run --no-sync modal run python/src/tunvord/remote/correctness.py::check \\
        --bars-commit <full hash> --engine-commit <full hash>

Every function has a server-side timeout. The app id is printed at the start; after a run, stop
it with `modal app stop <app id>` and check `modal app list` shows it stopped. Never rely on the
local client exiting.

The run fans out over SHARDS containers of CORES physical cores each. A container runs
transformers on its windows first, then one engine process per window in parallel (the engine
is single-threaded until the thread pool lands), and compares each window in memory, so no
logits are stored. The reference is regenerated from transformers every run.
"""

import hashlib
import json
import subprocess
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

from tunvord.correctness import FinalNorm, Report, compare_sequence, read_engine_output, write_token_file
from tunvord.reference import load_model
from tunvord.reference.textset import TextSet, load_textset, seed_from_commit, windows

VOLUME_NAME = "tunvord-correctness"
MOUNT = Path("/vol")
MODEL_KEY = "qwen3-0_6b"
GGUF_KEY = "qwen3-0_6b-bf16"

SHARDS = 25
CORES = 8  # physical cores, two vCPUs each
MEMORY_MIB = 12 * 1024
SHARD_TIMEOUT_S = 40 * 60
VERIFY_TIMEOUT_S = 15 * 60

# Standard (preemptible) rates from modal.com/pricing, read 2026-12-01, no region selected.
CPU_PER_CORE_S = 0.0000131
MEMORY_PER_GIB_S = 0.00000222

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
# Modal's client is only partly typed at these two calls, so they go through Any.
_from_registry: Any = modal.Image.from_registry  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
image: modal.Image = (
    _from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("libstdc++6")
    .pip_install("torch==2.15.0", index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "transformers==5.24.1",
        "tokenizers==0.23.3",
        "safetensors==0.8.0",
        "numpy==2.5.5",
        "gguf==0.19.0",
        "huggingface-hub==2.5.0",
    )
    .add_local_python_source("tunvord")
)
app = modal.App(VOLUME_NAME, image=image)


def repo_root() -> Path:
    """The repository, for the local entrypoints only: inside a container the module has no repo."""
    return Path(__file__).resolve().parents[4]


def estimate_cost(seconds_per_shard: float) -> float:
    """Dollars for one run: Modal bills the larger of requested and used CPU and memory."""
    per_shard = seconds_per_shard * (CORES * CPU_PER_CORE_S + MEMORY_MIB / 1024 * MEMORY_PER_GIB_S)
    return SHARDS * per_shard


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def pins(textset: TextSet, engine_sha256: str) -> list[tuple[str, int, str]]:
    """(path on the volume, size, sha256) for every input the check reads."""
    models = repo_root() / "models.toml"
    import tomllib

    gguf_pin = tomllib.loads(models.read_text(encoding="utf-8"))["gguf"][GGUF_KEY]
    out = [(f"models/{GGUF_KEY}.gguf", int(gguf_pin["size"]), str(gguf_pin["sha256"]))]
    out += [(f"hf/{MODEL_KEY}/{f.name}", f.size, f.sha256) for f in load_model(models, MODEL_KEY).files]
    out += [(f"books/{b.key}.txt", b.pin.size, b.pin.sha256) for b in textset.books]
    out.append(("bin/teacher_forced", -1, engine_sha256))
    return out


@app.function(cpu=1.0, memory=2048, timeout=VERIFY_TIMEOUT_S, volumes={str(MOUNT): volume})
def verify(expected: list[tuple[str, int, str]]) -> list[str]:
    """Every input on the volume against its pin; returns what differs."""
    problems: list[str] = []
    for rel, size, digest in expected:
        path = MOUNT / rel
        if not path.exists():
            problems.append(f"{rel}: missing")
        elif size >= 0 and path.stat().st_size != size:
            problems.append(f"{rel}: size {path.stat().st_size}, pinned {size}")
        elif sha256(path) != digest:
            problems.append(f"{rel}: sha256 differs from its pin")
    return problems


@app.function(cpu=float(CORES), memory=MEMORY_MIB, timeout=SHARD_TIMEOUT_S, volumes={str(MOUNT): volume})
def run_shard(textset: TextSet, seed: int, indices: list[int]) -> dict[str, Any]:
    import importlib

    started = time.monotonic()
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")
    tokenizers: Any = importlib.import_module("tokenizers")

    hf = MOUNT / "hf" / MODEL_KEY
    tokenizer = tokenizers.Tokenizer.from_file(str(hf / "tokenizer.json"))
    paths = {b.key: MOUNT / "books" / f"{b.key}.txt" for b in textset.books}
    chosen = [
        windows(textset, paths, lambda t: list(tokenizer.encode(t, add_special_tokens=False).ids), seed)[i]
        for i in indices
    ]

    # The reference: transformers in fp32 on CPU, every window before the engine starts.
    torch.manual_seed(0)
    torch.set_num_threads(CORES)
    torch.use_deterministic_algorithms(True)
    model = transformers.AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32)
    model.eval()
    references: list[tuple[Any, Any]] = []
    with torch.inference_mode():
        for w in chosen:
            out = model(input_ids=torch.from_numpy(w.tokens).unsqueeze(0), output_hidden_states=True)
            references.append(
                (out.logits[0].float().numpy(), torch.stack([h[0] for h in out.hidden_states]).float().numpy())
            )
    del model
    reference_s = time.monotonic() - started

    # The engine: one single-threaded process per window, all at once.
    gguf_path = MOUNT / "models" / f"{GGUF_KEY}.gguf"
    engine = MOUNT / "bin" / "teacher_forced"
    report = Report()
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        processes: list[subprocess.Popen[bytes]] = []
        for k, w in enumerate(chosen):
            write_token_file(work / f"tokens.{k}.gguf", [w.tokens])
            processes.append(
                subprocess.Popen(
                    [str(engine), str(gguf_path), str(work / f"tokens.{k}.gguf"), str(work / f"out.{k}.bin"), "f32"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                )
            )
        for k, p in enumerate(processes):
            _, err = p.communicate()
            if p.returncode != 0:
                raise RuntimeError(f"engine failed on window {indices[k]}: {err.decode(errors='replace')}")
        norm = FinalNorm.read(gguf_path)
        for k, w in enumerate(chosen):
            logits_ref, hidden_ref = references[k]
            n, vocab = logits_ref.shape
            layers, hidden = hidden_ref.shape[0] - 1, hidden_ref.shape[2]
            logits, residuals = read_engine_output(work / f"out.{k}.bin", n, vocab, layers, hidden)
            compare_sequence(report, f"{w.book} offset {w.offset}", logits_ref, hidden_ref, logits, residuals, norm)
    return {
        "report": asdict(report),
        "seconds": time.monotonic() - started,
        "reference_seconds": reference_s,
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
    }


def _textset() -> TextSet:
    return load_textset(repo_root() / "models.toml")


@app.local_entrypoint()
def upload(engine: str) -> None:
    """Puts every input on the volume once, then checks each against its pin on the server."""
    print(f"app id: {app.app_id}")
    textset = _textset()
    engine_path = Path(engine)
    models = repo_root() / "models.toml"
    snapshot = next((repo_root() / ".cache/hf" / "models--Qwen--Qwen3-0.6B" / "snapshots").iterdir())
    with volume.batch_upload(force=True) as uploads:
        batch: Any = uploads
        batch.put_file(str(repo_root() / ".cache/models" / f"{GGUF_KEY}.gguf"), f"/models/{GGUF_KEY}.gguf")
        for f in load_model(models, MODEL_KEY).files:
            batch.put_file(str(snapshot / f.name), f"/hf/{MODEL_KEY}/{f.name}")
        for b in textset.books:
            batch.put_file(str(repo_root() / ".cache/books" / f"{b.key}.txt"), f"/books/{b.key}.txt")
        batch.put_file(str(engine_path), "/bin/teacher_forced")
    problems = verify.remote(pins(textset, sha256(engine_path)))
    print("uploaded and verified" if not problems else "\n".join(problems))


@app.local_entrypoint()
def verify_inputs(engine_sha256: str) -> None:
    """Checks the inputs already on the volume against their pins, without uploading."""
    print(f"app id: {app.app_id}")
    problems = verify.remote(pins(_textset(), engine_sha256))
    print("verified" if not problems else "\n".join(problems))


@app.local_entrypoint()
def check(bars_commit: str, engine_commit: str, engine_sha256: str, out: str = "") -> None:
    print(f"app id: {app.app_id}")
    textset = _textset()
    seed = seed_from_commit(bars_commit)
    problems = verify.remote(pins(textset, engine_sha256))
    if problems:
        raise SystemExit("inputs on the volume don't match their pins:\n" + "\n".join(problems))
    total = len(textset.books) * textset.per_book
    shards = [list(range(i, total, SHARDS)) for i in range(SHARDS)]
    started = time.monotonic()
    results = list(run_shard.map([textset] * SHARDS, [seed] * SHARDS, shards))
    report = Report()
    for r in results:
        report.merge(Report(**r["report"]))
    slowest = max(r["seconds"] for r in results)
    summary = {
        **asdict(report),
        "passed": report.passed,
        "bars_commit": bars_commit,
        "seed": seed,
        "engine_commit": engine_commit,
        "engine_sha256": engine_sha256,
        "windows": total,
        "modal": {
            "app_id": app.app_id,
            "shards": SHARDS,
            "cores_per_shard": CORES,
            "memory_mib_per_shard": MEMORY_MIB,
            "wall_seconds": time.monotonic() - started,
            "shard_seconds": sorted(round(r["seconds"]) for r in results),
            "estimated_cost_usd": round(
                sum(r["seconds"] for r in results) * (CORES * CPU_PER_CORE_S + MEMORY_MIB / 1024 * MEMORY_PER_GIB_S),
                2,
            ),
            "cost_note": "estimate from the standard rates read 2026-12-01; the Modal dashboard has the real figure",
        },
        "versions": results[0]["versions"],
    }
    text = json.dumps(summary, indent=2)
    print(text)
    print(f"slowest shard {slowest:.0f} s")
    if out:
        Path(out).write_text(text + "\n", encoding="utf-8")
