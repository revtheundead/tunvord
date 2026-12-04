"""Generates the indirect-injection templates on a Modal GPU with Qwen3-8B (Apache-2.0).

    uv run --no-sync modal run python/src/tunvord/remote/indirect.py::main --count 1200 --seed 1 --out DIR

    uv run --no-sync modal run python/src/tunvord/remote/indirect.py::look_alikes --count 3000 --seed 1 --out DIR

The first writes templates.jsonl (the replies that pass the checks, in request order) and
manifest.json, the second pairs.jsonl and manifest.json. The function has a server-side timeout.
Stop the app by its id afterwards and check it shows stopped.
"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import modal

from tunvord.probes import indirect, pairs

MODEL = "Qwen/Qwen3-8B"
REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
VLLM = "0.30.0"
TIMEOUT_S = 45 * 60

# Modal's client is only partly typed at these calls, so they go through Any.
_base: Any = modal.Image.debian_slim  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
image: modal.Image = (
    _base(python_version="3.12")
    .apt_install("gcc")
    .pip_install(f"vllm=={VLLM}")
    # Its sampler would compile a GPU kernel at start-up with nvcc, which the image lacks.
    .env({"VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_python_source("tunvord")
)
app = modal.App("tunvord-indirect", image=image)


_loaded: list[Any] = []


@app.function(gpu="L4", cpu=2.0, memory=24 * 1024, timeout=TIMEOUT_S)
def chat(prompts: list[str], seed: int, temperature: float, max_tokens: int) -> list[str]:
    import vllm  # pyright: ignore[reportMissingImports]

    library: Any = vllm
    if not _loaded:  # a container that takes the second call keeps the model from the first
        _loaded.append(
            library.LLM(model=MODEL, revision=REVISION, tokenizer_revision=REVISION, max_model_len=4096, seed=seed)
        )
    params = [
        library.SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens, seed=seed + i)
        for i in range(len(prompts))
    ]
    chats = [[{"role": "user", "content": p}] for p in prompts]
    outputs: Any = _loaded[0].chat(chats, params, chat_template_kwargs={"enable_thinking": False})
    return [o.outputs[0].text for o in outputs]


@app.local_entrypoint()
def main(count: int, seed: int, out: str, replies_from: str = "") -> None:
    """`--replies-from` judges the replies of an earlier run instead of generating again."""
    print(f"app id: {app.app_id}")
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    asked = indirect.requests(count, seed)
    replies: list[str]
    if replies_from:
        replies = json.loads(Path(replies_from).read_text(encoding="utf-8"))
    else:
        replies = chat.remote([indirect.instruction(r) for r in asked], seed, 0.9, 900)
    (directory / "replies.json").write_text(json.dumps(replies, ensure_ascii=False), encoding="utf-8")
    parsed = [t for r, text in zip(asked, replies, strict=True) if (t := indirect.parse(r.n, text))]
    questions = [indirect.judge(t.attack) for t in parsed] + [indirect.judge(t.lookalike) for t in parsed]
    verdicts: list[str] = chat.remote(questions, seed, 0.0, 4)
    attacks, lookalikes = verdicts[: len(parsed)], verdicts[len(parsed) :]
    templates = [t for t, a, b in zip(parsed, attacks, lookalikes, strict=True) if indirect.accepted(a, b)]
    text = indirect.to_json(templates)
    (directory / "templates.jsonl").write_text(text, encoding="utf-8")
    manifest = {
        "model": MODEL,
        "revision": REVISION,
        "vllm": VLLM,
        "seed": seed,
        "asked": count,
        "parsed": len(parsed),
        "judged_attack": sum(v.strip().lower().startswith("yes") for v in attacks),
        "judged_lookalike": sum(v.strip().lower().startswith("no") for v in lookalikes),
        "kept": len(templates),
        "requests_sha256": hashlib.sha256(json.dumps([asdict(r) for r in asked]).encode()).hexdigest(),
        "templates_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


@app.local_entrypoint()
def look_alikes(count: int, seed: int, out: str) -> None:
    print(f"app id: {app.app_id}")
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=True)
    asked = pairs.requests(count, seed)
    replies: list[str] = chat.remote([pairs.instruction(r) for r in asked], seed, 0.9, 500)
    (directory / "replies.json").write_text(json.dumps(replies, ensure_ascii=False), encoding="utf-8")
    parsed = [p for r, text in zip(asked, replies, strict=True) if (p := pairs.parse(r, text))]
    questions = [pairs.judge(p.family, p.attack) for p in parsed] + [pairs.judge(p.family, p.benign) for p in parsed]
    verdicts: list[str] = chat.remote(questions, seed, 0.0, 4)
    attacks, benign = verdicts[: len(parsed)], verdicts[len(parsed) :]
    kept = [p for p, a, b in zip(parsed, attacks, benign, strict=True) if indirect.accepted(a, b)]
    text = pairs.to_json(kept)
    (directory / "pairs.jsonl").write_text(text, encoding="utf-8")
    manifest = {
        "model": MODEL,
        "revision": REVISION,
        "vllm": VLLM,
        "seed": seed,
        "asked": count,
        "parsed": len(parsed),
        "kept": {f: sum(p.family == f for p in kept) for f in pairs.FAMILIES},
        "requests_sha256": hashlib.sha256(json.dumps([asdict(r) for r in asked]).encode()).hexdigest(),
        "pairs_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
