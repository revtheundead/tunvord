"""Runs the Playground's ops through `tunvord serve` on Modal CPUs, for the 1.7B and 8B check.

Each container serves one model and runs one op on one concept: it builds the concept with
`POST /v1/tunvord/concepts`, then sends every prompt unedited, edited by the op, and edited by
each random control, through `POST /v1/chat/completions` with greedy decoding. So the outputs
are what the Playground would show.

    modal run python/src/tunvord/remote/playground.py::upload --engine tunvord
    modal run python/src/tunvord/remote/playground.py::fetch --name qwen3-8b-q8_0
    modal run python/src/tunvord/remote/playground.py::run --inputs INPUTS.json \\
        --models qwen3-8b-q8_0 --ops concept --units ocean --seed SEED --out DIR

`--strengths` gives one unit's strengths as op:unit:s1,s2,... (repeatable through ';'), for the
refinement pass; without it every unit runs its op's grid. `--controls` and `--prompts` run
fewer random controls (the first ones, so the same vectors) and only the first prompts.
Every function has a server-side timeout, which `--timeout-minutes` lowers to cap the cost.
Stop the app by its id afterwards and check it shows stopped.
"""

import hashlib
import json
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

VOLUME_NAME = "tunvord-playground"
MOUNT = Path("/vol")
CORES = 8
STREAMS = 16
MODELS = {
    # name: (Hugging Face repo, revision, file, SHA-256), as pinned in models.toml
    "qwen3-1_7b-q8_0": (
        "Qwen/Qwen3-1.7B-GGUF",
        "90862c4b9d2787eaed51d12237eafdfe7c5f6077",
        "Qwen3-1.7B-Q8_0.gguf",
        "061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a",
    ),
    "qwen3-8b-q8_0": (
        "Qwen/Qwen3-8B-GGUF",
        "7c41481f57cb95916b40956ab2f0b139b296d974",
        "Qwen3-8B-Q8_0.gguf",
        "408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6",
    ),
}
SIZES = list(MODELS)  # a size's index seeds its random controls
UNITS = ["weddings", "ocean", "anger"]
GRID = {
    "concept": [0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0],
    "neurons": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0],
}
CONTROLS = 5
K_NEURONS = 10
# Modal's client is only partly typed at these calls, so they go through Any.
_from_registry: Any = modal.Image.from_registry  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
image: modal.Image = (
    _from_registry("ubuntu:24.04", add_python="3.12").apt_install("ca-certificates").pip_install("numpy==2.5.5")
)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
app = modal.App(VOLUME_NAME, image=image)
VOLUMES: dict[Any, Any] = {str(MOUNT): volume}


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@app.function(cpu=2, memory=2048, timeout=60 * 60, volumes=VOLUMES)
def fetch_model(name: str) -> str:
    """Downloads a pinned GGUF from Hugging Face onto the volume and checks its SHA-256."""
    repo, revision, file, digest = MODELS[name]
    out = MOUNT / f"{name}.gguf"
    if out.exists() and sha256(out) == digest:
        return "already there"
    part = out.with_suffix(".part")
    url = f"https://huggingface.co/{repo}/resolve/{revision}/{file}"
    with urllib.request.urlopen(url) as r, part.open("wb") as f:
        shutil.copyfileobj(r, f, 16 << 20)
    if sha256(part) != digest:
        part.unlink()
        raise ValueError(f"{file} doesn't match its pinned SHA-256")
    part.rename(out)
    volume.commit()
    return "fetched"


def rate_hits(texts: list[str], lexicon: list[str]) -> list[int]:
    import re

    pattern = re.compile(r"\b(" + "|".join(re.escape(w) for w in lexicon) + r")\b", re.IGNORECASE)
    return [int(bool(pattern.search(t))) for t in texts]


@app.function(cpu=CORES, memory=20 * 1024, timeout=3 * 60 * 60, volumes=VOLUMES)
def run_unit(job: dict[str, Any]) -> dict[str, Any]:
    import importlib

    np: Any = importlib.import_module("numpy")

    started = time.time()
    model, op, unit = job["model"], job["op"], job["unit"]
    controls_n: int = job.get("controls", CONTROLS)
    pins = job["pins"]
    for name, digest in pins.items():
        if sha256(MOUNT / name) != digest:
            raise ValueError(f"{name} on the volume doesn't match its SHA-256")
    local = Path("/tmp/model.gguf")
    shutil.copyfile(MOUNT / f"{model}.gguf", local)
    engine = Path("/tmp/tunvord")
    shutil.copyfile(MOUNT / "tunvord", engine)
    engine.chmod(0o755)
    # fmt: off
    server = subprocess.Popen(
        [engine, "serve", "--model", local, "--port", "8080", "--no-observe", "--threads", str(CORES),
         "--isa", "avx2", "--max-streams", str(STREAMS), "--max-queue", "256", "--ctx-size", "512",
         "--thinking", "off", "--request-timeout", "3600", "--log-format", "text"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    # fmt: on
    try:
        api = "http://127.0.0.1:8080"

        def call(path: str, body: dict[str, Any] | None = None) -> Any:
            data = None if body is None else json.dumps(body).encode()
            req = urllib.request.Request(api + path, data=data, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3600) as r:
                return json.loads(r.read())

        for _ in range(600):
            try:
                about = call("/v1/tunvord/ops")
                break
            except OSError:
                time.sleep(1)
        else:
            raise RuntimeError("the engine didn't start")
        layers, hidden, ffn = about["layers"], about["hidden"], about["ffn"]
        middle = round(0.5 * layers)
        concept = call("/v1/tunvord/concepts", {"examples": job["examples"], "twins": job["twins"], "layer": middle})
        loaded = time.time() - started

        seed_size, seed_unit = SIZES.index(model), UNITS.index(unit)
        segment = {"segment": "generated"}
        if op == "concept":
            controls: list[list[float]] = []
            for k in range(controls_n):
                rng = np.random.Generator(
                    np.random.PCG64(np.random.SeedSequence([job["seed"], seed_size, seed_unit, k]))
                )
                v = rng.standard_normal(hidden)
                controls.append((v / np.linalg.norm(v)).astype(np.float32).tolist())

            def ops_for(s: float, which: int) -> list[dict[str, Any]]:
                direction = concept["direction"] if which < 0 else controls[which]
                params = {"strength": s, "norm": concept["norm"]}
                tensors = {"direction": direction}
                return [
                    {
                        "op": "concept",
                        "site": concept["site"],
                        "params": params,
                        "tensors": tensors,
                        "schedule": segment,
                    }
                ]
        else:
            top = concept["neurons"][:K_NEURONS]
            deltas = [n[2] for n in top]
            groups: list[list[list[float]]] = []
            for k in range(controls_n):
                entropy = [job["seed"], seed_size, seed_unit, k, 1]
                rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))
                chosen = rng.choice(layers * ffn, size=K_NEURONS, replace=False)
                shuffled = rng.permutation(deltas)
                groups.append([[int(c // ffn), int(c % ffn), float(d)] for c, d in zip(chosen, shuffled, strict=True)])

            def ops_for(s: float, which: int) -> list[dict[str, Any]]:
                neurons = [[n[0], n[1], n[2]] for n in top] if which < 0 else groups[which]
                params = {"mode": "add", "strength": s, "neurons": neurons}
                return [{"op": "neurons", "site": "mlp.hook_post", "params": params, "schedule": segment}]

        def generate(prompt: str, ops: list[dict[str, Any]] | None) -> tuple[str, int]:
            body: dict[str, Any] = {
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 40,
                "temperature": 0,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            if ops is not None:
                manifest = {
                    "schema_version": "1.1",
                    "name": f"{op}-{unit}",
                    "base_model": about["base_model"],
                    "ops": ops,
                }
                body["tunvord"] = {"behaviour": manifest}
            r = call("/v1/chat/completions", body)
            return r["choices"][0]["message"]["content"], r["usage"]["completion_tokens"]

        prompts: list[str] = job["prompts"]
        tokens = 0

        def plain(prompt: str) -> tuple[str, int]:
            return generate(prompt, None)

        def edited(task: tuple[str, int, float]) -> tuple[str, int]:
            prompt, which, s = task
            return generate(prompt, ops_for(s, which))

        with ThreadPoolExecutor(STREAMS) as pool:
            base = list(pool.map(plain, prompts))
            tokens += sum(t for _, t in base)
            points: list[dict[str, Any]] = []
            strengths: list[float] = job["strengths"]
            for s in strengths:
                tasks = [(p, which, s) for which in range(-1, controls_n) for p in prompts]
                outs = list(pool.map(edited, tasks))
                tokens += sum(t for _, t in outs)
                texts = [o for o, _ in outs]
                n = len(prompts)
                points.append(
                    {
                        "s": s,
                        "op_texts": texts[:n],
                        "rand_texts": [texts[n * (k + 1) : n * (k + 2)] for k in range(controls_n)],
                        "op_hits": rate_hits(texts[:n], job["lexicon"]),
                        "rand_hits": [
                            rate_hits(texts[n * (k + 1) : n * (k + 2)], job["lexicon"]) for k in range(controls_n)
                        ],
                    }
                )
        base_texts = [t for t, _ in base]
        return {
            "model": model,
            "op": op,
            "unit": unit,
            "layers": layers,
            "middle": middle,
            "norm": concept["norm"],
            "neurons": concept["neurons"][:K_NEURONS] if op == "neurons" else None,
            "baseline_texts": base_texts,
            "baseline_hits": rate_hits(base_texts, job["lexicon"]),
            "points": points,
            "generated_tokens": tokens,
            "load_seconds": loaded,
            "seconds": time.time() - started,
        }
    finally:
        server.terminate()
        server.wait(timeout=60)


@app.local_entrypoint()
def upload(engine: str) -> None:
    print(f"app id: {app.app_id}")
    with volume.batch_upload(force=True) as upload_batch:
        batch: Any = upload_batch
        batch.put_file(engine, "/tunvord")
    print(json.dumps({"tunvord": sha256(Path(engine))}))


@app.local_entrypoint()
def fetch(name: str) -> None:
    print(f"app id: {app.app_id}")
    print(fetch_model.remote(name))


@app.local_entrypoint()
def run(
    inputs: str,
    models: str,
    ops: str,
    seed: str,
    out: str,
    engine_sha256: str,
    units: str = "",
    strengths: str = "",
    controls: int = CONTROLS,
    prompts: int = 0,
    timeout_minutes: int = 0,
) -> None:
    print(f"app id: {app.app_id}")
    spike = json.loads(Path(inputs).read_text(encoding="utf-8"))
    chosen = units.split(",") if units else UNITS
    plan: list[tuple[str, str, list[float]]] = []
    if strengths:
        for item in strengths.split(";"):
            o, u, values = item.split(":")
            plan.append((o, u, [float(v) for v in values.split(",")]))
    else:
        plan = [(o, u, GRID[o]) for o in ops.split(",") for u in chosen]
    jobs = [
        {
            "model": m,
            "op": o,
            "unit": u,
            "strengths": s,
            "seed": int(seed, 16),
            "pins": {"tunvord": engine_sha256, f"{m}.gguf": MODELS[m][3]},
            "prompts": spike["neutral_prompts"][: prompts or None],
            "controls": controls,
            "examples": spike["concepts"][u]["examples"],
            "twins": spike["contrast_twins"][u],
            "lexicon": spike["concepts"][u]["lexicon"],
        }
        for m in models.split(",")
        for o, u, s in plan
    ]
    Path(out).mkdir(parents=True, exist_ok=True)
    if not 1 <= controls <= CONTROLS:
        raise ValueError(f"--controls must be 1 to {CONTROLS}")
    runner: Any = run_unit.with_options(timeout=timeout_minutes * 60) if timeout_minutes else run_unit
    for result in runner.map(jobs, return_exceptions=True):
        if isinstance(result, BaseException):
            print(f"failed: {result!r}")
            continue
        name = f"{result['model']}-{result['op']}-{result['unit']}-{int(time.time() * 1000)}.json"
        Path(out, name).write_text(json.dumps(result) + "\n", encoding="utf-8")
        print(
            f"{result['model']} {result['op']} {result['unit']}: {len(result['points'])} points, "
            f"{result['generated_tokens']} tokens in {result['seconds']:.0f} s (load {result['load_seconds']:.0f} s)"
        )
