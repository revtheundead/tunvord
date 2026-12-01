"""Write reference token ids and fp32 logits for a pinned model, teacher-forced, on CPU.

    uv run --extra reference python -m tunvord.reference --model qwen3-0_6b
    uv run --extra reference python -m tunvord.reference --model tiny

Downloads the pinned files with huggingface_hub, checks each against models.toml, runs
transformers in float32 on the bf16 weights, and writes reference.safetensors and
manifest.json to the output folder. Per prompt it holds `tokens.<i>`, `logits.<i>` and
`hidden.<i>`, the hidden states transformers returns: the embeddings, the residual stream
after each layer but the last, and the last layer's output after the final norm.

`--model tiny` builds the tiny test model (tunvord.testdata) in transformers instead, from the
same weights the fixtures hold, and writes its reference to tests/fixtures/, where it is
committed. It is a GGUF of F32 tensors, so the C++ tests read it with the engine's own reader.
Besides tokens and logits it records `hidden.<i>`, the hidden states transformers returns: the
embeddings, the residual stream after each layer but the last, and the last layer's output
after the final norm.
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
            result = model(input_ids=ids, output_hidden_states=True)
            tensors[f"tokens.{i}"] = ids[0].to(torch.int64).contiguous()
            tensors[f"logits.{i}"] = result.logits[0].to(torch.float32).contiguous()
            tensors[f"hidden.{i}"] = torch.stack([h[0] for h in result.hidden_states]).to(torch.float32).contiguous()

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


# Token sequences for the tiny model: lengths that cross the 32-token KV block boundaries.
TINY_LENGTHS = (1, 7, 33, 70)


def run_tiny(out: Path, threads: int) -> Path:
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")
    np: Any = importlib.import_module("numpy")
    gguf: Any = importlib.import_module("gguf")
    testdata: Any = importlib.import_module("tunvord.testdata")

    cfg = testdata.TINY
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    config = transformers.Qwen3Config(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_hidden_layers=cfg.num_hidden_layers,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        max_position_embeddings=cfg.max_position_embeddings,
        rope_theta=cfg.rope_theta,
        rms_norm_eps=cfg.rms_norm_eps,
        tie_word_embeddings=True,
        attention_bias=False,
        hidden_act="silu",
        torch_dtype="float32",
    )
    model = transformers.Qwen3ForCausalLM(config).to(torch.float32)
    weights = {k: torch.from_numpy(v.copy()) for k, v in testdata.tiny_weights(cfg).items()}
    missing, unexpected = model.load_state_dict(weights, strict=False)
    # The output matrix is tied to the embeddings, so lm_head is the only name not in the file.
    if set(missing) != {"lm_head.weight"} or unexpected:
        raise SystemExit(f"tiny weights don't fit Qwen3: missing {missing}, unexpected {unexpected}")
    model.tie_weights()
    model.eval()

    rng = np.random.Generator(np.random.PCG64(testdata.SEED + 2))
    n_normal = cfg.vocab_size - len(testdata.SPECIAL_TOKENS)
    tensors: dict[str, Any] = {}
    with torch.inference_mode():
        for i, length in enumerate(TINY_LENGTHS):
            ids = torch.from_numpy(rng.integers(0, n_normal, size=(1, length), dtype=np.int64))
            result = model(input_ids=ids, output_hidden_states=True)
            tensors[f"tokens.{i}"] = ids[0].numpy().astype(np.int32)
            tensors[f"logits.{i}"] = result.logits[0].to(torch.float32).numpy()
            tensors[f"hidden.{i}"] = torch.stack([h[0] for h in result.hidden_states]).to(torch.float32).numpy()

    out.mkdir(parents=True, exist_ok=True)
    data = out / "tiny-qwen3-reference.gguf"
    writer = gguf.GGUFWriter(str(data), "reference")
    writer.add_uint32("reference.sequences", len(TINY_LENGTHS))
    for name, value in tensors.items():
        if value.dtype == np.int32:
            # Token ids as float32: exact below 2^24, and every reader handles F32.
            writer.add_tensor(name, value.astype(np.float32))
        else:
            writer.add_tensor(name, np.ascontiguousarray(value))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    manifest: dict[str, Any] = {
        "model": "tiny",
        "lengths": list(TINY_LENGTHS),
        "compute": {"dtype": "float32", "device": "cpu", "threads": threads, "teacher_forced": True},
        "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
        "output_sha256": sha256_file(data),
    }
    (out / "tiny-qwen3-reference.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tunvord.reference", description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--model", default="qwen3-0_6b", help="a [reference.<key>] entry of models.toml")
    parser.add_argument("--models", type=Path, default=Path("models.toml"))
    parser.add_argument("--out", type=Path, default=None, help="default .cache/reference/<model>")
    parser.add_argument("--cache", type=Path, default=Path(".cache/hf"), help="download cache")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if args.model == "tiny":
        written_tiny = run_tiny(args.out or Path("tests/fixtures"), args.threads)
        print(f"wrote {written_tiny}")
        return 0
    out = args.out or Path(".cache/reference") / args.model
    written = run(args.models, args.model, out, args.cache, args.threads)
    print(f"wrote {written / 'reference.safetensors'} and {written / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
