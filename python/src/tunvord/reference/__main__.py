"""Write reference token ids and fp32 logits for a pinned model, teacher-forced, on CPU.

    uv run --extra reference python -m tunvord.reference --model qwen3-0_6b

Downloads the pinned files with huggingface_hub, checks each against models.toml, runs
transformers in float32 on the bf16 weights, and writes reference.safetensors (one token and
one logits tensor per prompt) and manifest.json to the output folder.
"""

import argparse
import importlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

from tunvord.reference import check_file, load_model, load_prompts, prompts_sha256, sha256_file


def run(models_toml: Path, key: str, out: Path, cache: Path, threads: int) -> Path:
    # The reference extra's libraries are untyped at this boundary, so they're imported as Any
    # and kept out of the light base install (importing tunvord never loads them).
    huggingface_hub: Any = importlib.import_module("huggingface_hub")
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")
    save_file: Any = importlib.import_module("safetensors.torch").save_file

    model_pin = load_model(models_toml, key)
    local: Path | None = None
    for pin in model_pin.files:
        path = Path(
            huggingface_hub.hf_hub_download(model_pin.repo, pin.name, revision=model_pin.revision, cache_dir=str(cache))
        )
        check_file(path, pin)
        local = path.parent
    assert local is not None

    torch.manual_seed(0)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(local)
    model = transformers.AutoModelForCausalLM.from_pretrained(local, dtype=torch.float32)
    model.eval()

    prompts = load_prompts()
    tensors: dict[str, Any] = {}
    with torch.inference_mode():
        for i, prompt in enumerate(prompts):
            ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
            logits = model(input_ids=ids).logits[0].to(torch.float32).contiguous()
            tensors[f"tokens.{i}"] = ids[0].to(torch.int64).contiguous()
            tensors[f"logits.{i}"] = logits

    out.mkdir(parents=True, exist_ok=True)
    data = out / "reference.safetensors"
    save_file(tensors, str(data))
    manifest: dict[str, Any] = {
        "model": {"key": key, "repo": model_pin.repo, "revision": model_pin.revision},
        "files": {pin.name: pin.sha256 for pin in model_pin.files},
        "prompts": len(prompts),
        "prompts_sha256": prompts_sha256(prompts),
        "compute": {"dtype": "float32", "device": "cpu", "threads": threads, "teacher_forced": True},
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "huggingface_hub": huggingface_hub.__version__,
        },
        "output_sha256": sha256_file(data),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tunvord.reference", description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--model", default="qwen3-0_6b", help="a [reference.<key>] entry of models.toml")
    parser.add_argument("--models", type=Path, default=Path("models.toml"))
    parser.add_argument("--out", type=Path, default=None, help="default .cache/reference/<model>")
    parser.add_argument("--cache", type=Path, default=Path(".cache/hf"), help="download cache")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    out = args.out or Path(".cache/reference") / args.model
    written = run(args.models, args.model, out, args.cache, args.threads)
    print(f"wrote {written / 'reference.safetensors'} and {written / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
