"""A Qwen3 Hugging Face checkpoint as a BF16 GGUF, written with gguf-py, numpy and the standard
library only.

    uv run --no-sync python -m tunvord.reference.convert --model qwen3-0_6b --out qwen3-0_6b-bf16.gguf

CI uses it to build the model the PR slice runs on, from the pinned Hugging Face files, without
llama.cpp's converter and its torch dependency. It writes what the engine reads: the
hyperparameters, the byte-level BPE vocabulary and chat template, matrices as the checkpoint's
BF16 bytes unchanged and norm vectors as F32, under llama.cpp's tensor names. A tied output
matrix isn't written a second time; the engine reads the embeddings for it.
"""

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import numpy.typing as npt

from tunvord.reference import PinnedFile, check_file, load_model
from tunvord.testdata import gguf_name


def read_safetensors(path: Path) -> dict[str, tuple[str, list[int], memoryview]]:
    """name -> (dtype, shape, raw bytes) for each tensor, from the file's JSON header."""
    data = memoryview(path.read_bytes())
    (header_size,) = struct.unpack("<Q", data[:8])
    header: dict[str, Any] = json.loads(bytes(data[8 : 8 + header_size]))
    base = 8 + header_size
    out: dict[str, tuple[str, list[int], memoryview]] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        begin, end = info["data_offsets"]
        out[name] = (info["dtype"], list(info["shape"]), data[base + begin : base + end])
    return out


def _bf16_to_f32(raw: memoryview, shape: list[int]) -> npt.NDArray[np.float32]:
    bits = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
    return bits.view(np.float32).reshape(shape)


def vocabulary(snapshot: Path, vocab_size: int) -> tuple[list[str], list[int], list[str], dict[str, int]]:
    """Tokens in id order, their types, the merges, and the special tokens' ids."""
    tokenizer: dict[str, Any] = json.loads((snapshot / "tokenizer.json").read_text(encoding="utf-8"))
    model = tokenizer["model"]
    by_id: dict[int, str] = {int(i): t for t, i in model["vocab"].items()}
    types: dict[int, int] = dict.fromkeys(by_id, int(gguf.TokenType.NORMAL))
    ids: dict[str, int] = {}
    for added in tokenizer["added_tokens"]:
        by_id[int(added["id"])] = added["content"]
        # As llama.cpp's converter decides: special tokens, and any added token written like
        # <|...|> (Qwen's FIM tokens aren't marked special but are control tokens there).
        content: str = added["content"]
        looks_special = content.startswith("<|") and content.endswith("|>")
        kind = gguf.TokenType.CONTROL if added["special"] or looks_special else gguf.TokenType.USER_DEFINED
        types[int(added["id"])] = int(kind)
        ids[added["content"]] = int(added["id"])
    tokens: list[str] = []
    token_types: list[int] = []
    for i in range(vocab_size):
        if i in by_id:
            tokens.append(by_id[i])
            token_types.append(types[i])
        else:
            tokens.append(f"[PAD{i}]")  # the embedding matrix is wider than the vocabulary
            token_types.append(int(gguf.TokenType.UNUSED))
    merges = [m if isinstance(m, str) else " ".join(m) for m in model["merges"]]
    return tokens, token_types, merges, ids


def convert(snapshot: Path, out: Path) -> None:
    config: dict[str, Any] = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    tokenizer_config: dict[str, Any] = json.loads((snapshot / "tokenizer_config.json").read_text(encoding="utf-8"))
    if config["model_type"] != "qwen3":
        raise ValueError(f"only Qwen3 checkpoints are supported, not {config['model_type']}")

    w = gguf.GGUFWriter(str(out), "qwen3")
    w.add_type("model")
    w.add_block_count(config["num_hidden_layers"])
    w.add_context_length(config["max_position_embeddings"])
    w.add_embedding_length(config["hidden_size"])
    w.add_feed_forward_length(config["intermediate_size"])
    w.add_head_count(config["num_attention_heads"])
    w.add_head_count_kv(config["num_key_value_heads"])
    w.add_rope_freq_base(float(config["rope_theta"]))
    w.add_layer_norm_rms_eps(float(config["rms_norm_eps"]))
    w.add_key_length(config["head_dim"])
    w.add_value_length(config["head_dim"])
    w.add_file_type(int(gguf.LlamaFileType.MOSTLY_BF16))

    tokens, types, merges, ids = vocabulary(snapshot, config["vocab_size"])
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_eos_token_id(ids[tokenizer_config["eos_token"]])
    pad = tokenizer_config.get("pad_token") or "<|endoftext|>"
    w.add_pad_token_id(ids[pad])
    w.add_bos_token_id(ids["<|endoftext|>"])
    w.add_add_bos_token(False)
    w.add_bool("tokenizer.ggml.normalizer.nfc", True)
    w.add_chat_template(tokenizer_config["chat_template"])

    tensors: dict[str, tuple[str, list[int], memoryview]] = {}
    for shard in sorted(snapshot.glob("*.safetensors")):
        tensors.update(read_safetensors(shard))
    for name in sorted(tensors, key=_order):
        dtype, shape, raw = tensors[name]
        if dtype != "BF16":
            raise ValueError(f"{name} is {dtype}; expected BF16")
        if name == "lm_head.weight":
            if config.get("tie_word_embeddings", False):
                continue
            target = "output.weight"
        else:
            target = gguf_name(name)
        if len(shape) == 1:
            w.add_tensor(target, _bf16_to_f32(raw, shape))
        else:
            w.add_tensor(
                target,
                np.frombuffer(raw, dtype=np.uint16).reshape(shape),
                raw_dtype=gguf.GGMLQuantizationType.BF16,
            )
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _order(name: str) -> tuple[int, int, str]:
    """Embeddings, then layers in order, then the final norm and output, as llama.cpp writes them."""
    if name.startswith("model.embed_tokens"):
        return (0, 0, name)
    if name.startswith("model.layers."):
        return (1, int(name.split(".")[2]), name)
    return (2, 0, name)


def download(url: str, path: Path, pin: PinnedFile) -> None:
    """Fetches url to path unless a copy that matches its pin is there, then checks it."""
    import urllib.request

    if path.exists():
        try:
            check_file(path, pin)
            return
        except SystemExit:  # check_file's way of saying it differs
            path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "tunvord-convert"})
    with urllib.request.urlopen(request, timeout=60) as response, part.open("wb") as out:
        while block := response.read(1 << 22):
            out.write(block)
    part.replace(path)
    check_file(path, pin)


def main(argv: list[str] | None = None) -> int:
    summary = (__doc__ or "").split("\n")[0]
    parser = argparse.ArgumentParser(prog="python -m tunvord.reference.convert", description=summary)
    parser.add_argument("--model", required=True, help="a [reference.<key>] in models.toml")
    parser.add_argument("--models-toml", type=Path, default=Path("models.toml"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/hf-files"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    pin = load_model(args.models_toml, args.model)
    snapshot = args.cache / pin.repo.replace("/", "--") / pin.revision
    for f in pin.files:
        download(f"https://huggingface.co/{pin.repo}/resolve/{pin.revision}/{f.name}", snapshot / f.name, f)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    convert(snapshot, args.out)
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
