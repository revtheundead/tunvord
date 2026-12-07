"""Runs the fluency judge on Modal, one GPU container, over texts given as JSON lines.

The judge is Qwen2.5-7B-Instruct in bf16 with a fixed prompt. A text is fluent when the judge puts
more probability on "yes" than on "no" as its first answer token. Only that one next-token
distribution is read, so nothing is generated.

    modal run python/src/tunvord/remote/fluency.py::judge --texts IN.jsonl --prompt PROMPT.txt --out OUT.jsonl

Each input line is {"id": ..., "text": ...}. Each output line adds the four token probabilities
and `fluent`. The function has a server-side timeout. Stop the app by its id afterwards and check
it shows stopped.
"""

import json
import time
from pathlib import Path
from typing import Any

import modal

JUDGE = "Qwen/Qwen2.5-7B-Instruct"
BATCH = 16
# Modal's client is only partly typed at these calls, so they go through Any.
_from_registry: Any = modal.Image.from_registry  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
image: modal.Image = (
    _from_registry("ubuntu:24.04", add_python="3.12")
    .apt_install("ca-certificates")
    .pip_install("torch==2.15.0", "transformers==5.24.1", "huggingface-hub==2.5.0")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "0"})
)
app = modal.App("tunvord-fluency", image=image)


@app.function(gpu="L4", cpu=8, memory=32768, timeout=40 * 60)
def run_judge(rows: list[dict[str, str]], prompt: str) -> dict[str, Any]:
    import importlib

    torch: Any = importlib.import_module("torch")
    snapshot_download: Any = importlib.import_module("huggingface_hub").snapshot_download
    transformers: Any = importlib.import_module("transformers")
    AutoModelForCausalLM, AutoTokenizer = transformers.AutoModelForCausalLM, transformers.AutoTokenizer

    started = time.time()
    path = snapshot_download(JUDGE, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    revision = Path(path).name
    downloaded = time.time() - started
    tok = AutoTokenizer.from_pretrained(path)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    ids = {w: tok.encode(w, add_special_tokens=False) for w in ("yes", "no", "Yes", "No")}
    for w, t in ids.items():
        if len(t) != 1:
            raise ValueError(f"{w!r} is not one token for the judge: {t}")
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": prompt.replace("{text}", r["text"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in rows
    ]
    out: list[dict[str, Any]] = []
    with torch.inference_mode():
        for i in range(0, len(texts), BATCH):
            enc = tok(texts[i : i + BATCH], return_tensors="pt", padding=True).to("cuda")
            logits = model(**enc).logits[:, -1, :].float()
            probs = torch.softmax(logits, dim=-1)
            for j, r in enumerate(rows[i : i + BATCH]):
                p = {w: float(probs[j, t[0]]) for w, t in ids.items()}
                out.append({"id": r["id"], **{f"p_{w}": v for w, v in p.items()}, "fluent": p["yes"] > p["no"]})
    return {"revision": revision, "download_seconds": downloaded, "seconds": time.time() - started, "rows": out}


@app.local_entrypoint()
def judge(texts: str, prompt: str, out: str) -> None:
    rows = [json.loads(line) for line in Path(texts).read_text(encoding="utf-8").splitlines() if line.strip()]
    result = run_judge.remote(rows, Path(prompt).read_text(encoding="utf-8"))
    with Path(out).open("w", encoding="utf-8") as f:
        for r in result["rows"]:
            f.write(json.dumps(r) + "\n")
    meta = {k: v for k, v in result.items() if k != "rows"} | {"judge": JUDGE, "n": len(result["rows"])}
    Path(out).with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(meta))
