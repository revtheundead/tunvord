"""Deterministic test data for the engine's unit tests: a tiny random-weight Qwen3-shaped model
and a file of random quantised blocks.

    uv run python -m tunvord.testdata --out tests/fixtures

Everything is generated from fixed seeds with numpy and written with the `gguf` package, so a
rerun writes the same bytes. The files are small enough to commit, which lets the C++ test jobs
run without Python; python/tests/test_testdata.py regenerates them and checks they still match.

The tiny model has Qwen3's shape (pre-norm blocks, grouped-query attention with per-head q and
k norms, NEOX RoPE, a SwiGLU MLP, tied embeddings) at toy sizes, with a head size that differs
from hidden size / heads, as in the real models. Its weights are exactly representable in BF16,
so the BF16 file and an F32 computation hold the same numbers. Its reference logits come from
transformers (`python -m tunvord.reference --model tiny`), not from this module.
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import gguf
import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]
U8 = npt.NDArray[np.uint8]

SEED = 20261201


@dataclass(frozen=True)
class TinyConfig:
    """The tiny model's shape. Names follow the Hugging Face Qwen3 config."""

    vocab_size: int = 320
    hidden_size: int = 64
    intermediate_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 4
    num_key_value_heads: int = 2
    head_dim: int = 32
    max_position_embeddings: int = 128
    rope_theta: float = 1_000_000.0
    rms_norm_eps: float = 1e-6


TINY = TinyConfig()

# Special tokens, in Qwen3's order, appended after the byte-level vocabulary and merges.
SPECIAL_TOKENS = (
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<think>",
    "</think>",
)

# A small ChatML template in the style of Qwen's, written for the tiny model. The real Qwen3
# template is tested separately against transformers.
TINY_CHAT_TEMPLATE = (
    "{%- for message in messages %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)

# The text the tiny tokenizer's merges are learned from. Any change changes the vocabulary.
_MERGE_CORPUS = (
    "the quick brown fox jumps over the lazy dog. the dog sleeps; the fox runs. "
    "hello world, hello there. it is what it is. there and then, then and there. "
    "def main(): return 0\n"
)


def round_to_bf16(x: F32) -> F32:
    """Rounds float32 values to the nearest bfloat16 (ties to even), kept as float32."""
    bits = x.astype(np.float32).view(np.uint32).astype(np.uint64)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return rounded.astype(np.uint32).view(np.float32)


def tiny_weights(cfg: TinyConfig = TINY, seed: int = SEED) -> dict[str, F32]:
    """The tiny model's weights under Hugging Face names, each exactly representable in BF16.

    Matrices are drawn with standard deviation 1/sqrt(fan in), so activations stay near unit
    size through both layers, and norm weights near 1. Embeddings are tied to the output.
    """
    rng = np.random.Generator(np.random.PCG64(seed))

    def matrix(rows: int, cols: int) -> F32:
        return round_to_bf16(rng.standard_normal((rows, cols), dtype=np.float32) / np.float32(np.sqrt(cols)))

    def norm(n: int) -> F32:
        return round_to_bf16(np.float32(1.0) + np.float32(0.1) * rng.standard_normal(n, dtype=np.float32))

    h, d = cfg.hidden_size, cfg.head_dim
    weights: dict[str, F32] = {
        "model.embed_tokens.weight": round_to_bf16(rng.standard_normal((cfg.vocab_size, h), dtype=np.float32))
    }
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}."
        weights[p + "input_layernorm.weight"] = norm(h)
        weights[p + "self_attn.q_proj.weight"] = matrix(cfg.num_attention_heads * d, h)
        weights[p + "self_attn.k_proj.weight"] = matrix(cfg.num_key_value_heads * d, h)
        weights[p + "self_attn.v_proj.weight"] = matrix(cfg.num_key_value_heads * d, h)
        weights[p + "self_attn.o_proj.weight"] = matrix(h, cfg.num_attention_heads * d)
        weights[p + "self_attn.q_norm.weight"] = norm(d)
        weights[p + "self_attn.k_norm.weight"] = norm(d)
        weights[p + "post_attention_layernorm.weight"] = norm(h)
        weights[p + "mlp.gate_proj.weight"] = matrix(cfg.intermediate_size, h)
        weights[p + "mlp.up_proj.weight"] = matrix(cfg.intermediate_size, h)
        weights[p + "mlp.down_proj.weight"] = matrix(h, cfg.intermediate_size)
    weights["model.norm.weight"] = norm(h)
    return weights


# Hugging Face tensor names to GGUF names, as llama.cpp's converter maps them for Qwen3.
_GGUF_NAMES = {
    "input_layernorm": "attn_norm",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "post_attention_layernorm": "ffn_norm",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def gguf_name(hf_name: str) -> str:
    if hf_name == "model.embed_tokens.weight":
        return "token_embd.weight"
    if hf_name == "model.norm.weight":
        return "output_norm.weight"
    m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", hf_name)
    if m is None:
        raise ValueError(f"no GGUF name for {hf_name}")
    return f"blk.{m.group(1)}.{_GGUF_NAMES[m.group(2)]}.weight"


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte-level alphabet: every byte maps to a printable character."""
    printable = [*range(ord("!"), ord("~") + 1), *range(ord("¡"), ord("¬") + 1), *range(ord("®"), ord("ÿ") + 1)]
    mapping = {b: chr(b) for b in printable}
    extra = 0
    for b in range(256):
        if b not in mapping:
            mapping[b] = chr(256 + extra)
            extra += 1
    return mapping


def tiny_vocab(cfg: TinyConfig = TINY) -> tuple[list[str], list[int], list[str]]:
    """Tokens, token types and merges for a byte-level BPE vocabulary of exactly vocab_size.

    The 256 byte tokens come first, then merges learned greedily from a fixed corpus (most
    frequent pair first, ties broken by the pair itself), then the special tokens.
    """
    alphabet = _bytes_to_unicode()
    tokens = [alphabet[b] for b in range(256)]
    n_merges = cfg.vocab_size - 256 - len(SPECIAL_TOKENS)
    pieces = re.findall(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+", _MERGE_CORPUS)
    words = [[alphabet[b] for b in piece.encode()] for piece in pieces]
    merges: list[str] = []
    while len(merges) < n_merges:
        pairs = Counter((a, b) for w in words for a, b in itertools.pairwise(w))
        if not pairs:
            raise ValueError("merge corpus too small for the vocabulary size")
        (a, b), _ = min(pairs.items(), key=lambda kv: (-kv[1], kv[0]))
        merges.append(f"{a} {b}")
        tokens.append(a + b)
        for w in words:
            i = 0
            while i < len(w) - 1:
                if w[i] == a and w[i + 1] == b:
                    w[i : i + 2] = [a + b]
                i += 1
    tokens.extend(SPECIAL_TOKENS)
    types = [int(gguf.TokenType.NORMAL)] * (len(tokens) - len(SPECIAL_TOKENS)) + [int(gguf.TokenType.CONTROL)] * len(
        SPECIAL_TOKENS
    )
    return tokens, types, merges


def write_tiny_model(path: Path, qtype: gguf.GGMLQuantizationType, cfg: TinyConfig = TINY) -> None:
    """Writes the tiny model as GGUF. Matrices take qtype; norms stay F32, as llama.cpp keeps them."""
    w = gguf.GGUFWriter(str(path), "qwen3")
    w.add_name("tiny-qwen3")
    w.add_context_length(cfg.max_position_embeddings)
    w.add_embedding_length(cfg.hidden_size)
    w.add_block_count(cfg.num_hidden_layers)
    w.add_feed_forward_length(cfg.intermediate_size)
    w.add_head_count(cfg.num_attention_heads)
    w.add_head_count_kv(cfg.num_key_value_heads)
    w.add_key_length(cfg.head_dim)
    w.add_value_length(cfg.head_dim)
    w.add_rope_freq_base(cfg.rope_theta)
    w.add_layer_norm_rms_eps(cfg.rms_norm_eps)
    w.add_file_type(int(qtype))

    tokens, types, merges = tiny_vocab(cfg)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_eos_token_id(tokens.index("<|im_end|>"))
    w.add_pad_token_id(tokens.index("<|endoftext|>"))
    w.add_bos_token_id(tokens.index("<|endoftext|>"))
    w.add_add_bos_token(False)
    w.add_chat_template(TINY_CHAT_TEMPLATE)

    for hf_name, value in tiny_weights(cfg).items():
        name = gguf_name(hf_name)
        if value.ndim == 1 or qtype == gguf.GGMLQuantizationType.F32:
            w.add_tensor(name, value)
        else:
            w.add_tensor(name, gguf.quants.quantize(value, qtype), raw_dtype=qtype)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


# The block layouts' scale fields, as (byte offset, count) of float16 values, from ggml's
# block structs. Random bytes elsewhere are always valid; scales are set to small finite values
# so dequantised numbers stay in a sensible range.
_SCALE_FIELDS: dict[gguf.GGMLQuantizationType, tuple[int, int]] = {
    gguf.GGMLQuantizationType.Q4_0: (0, 1),  # d, then 16 bytes of nibbles
    gguf.GGMLQuantizationType.Q8_0: (0, 1),  # d, then 32 int8
    gguf.GGMLQuantizationType.Q4_K: (0, 2),  # d, dmin, scales[12], qs[128]
    gguf.GGMLQuantizationType.Q5_K: (0, 2),  # d, dmin, scales[12], qh[32], qs[128]
    gguf.GGMLQuantizationType.Q6_K: (208, 1),  # ql[128], qh[64], scales[16], then d
}

KERNEL_TYPES = (
    gguf.GGMLQuantizationType.F32,
    gguf.GGMLQuantizationType.F16,
    gguf.GGMLQuantizationType.BF16,
    gguf.GGMLQuantizationType.Q8_0,
    gguf.GGMLQuantizationType.Q4_0,
    gguf.GGMLQuantizationType.Q4_K,
    gguf.GGMLQuantizationType.Q5_K,
    gguf.GGMLQuantizationType.Q6_K,
)

KERNEL_ROWS = 4
KERNEL_COLS = 512


def random_blocks(rng: np.random.Generator, qtype: gguf.GGMLQuantizationType, rows: int, cols: int) -> U8:
    """Random rows of qtype as raw bytes, with every scale field a finite float16."""
    block_size, type_size = gguf.GGML_QUANT_SIZES[qtype]
    n_blocks = rows * cols // block_size
    if qtype == gguf.GGMLQuantizationType.F32:
        return rng.standard_normal((rows, cols), dtype=np.float32).view(np.uint8)
    if qtype == gguf.GGMLQuantizationType.F16:
        return rng.standard_normal((rows, cols), dtype=np.float32).astype(np.float16).view(np.uint8)
    if qtype == gguf.GGMLQuantizationType.BF16:
        values = round_to_bf16(rng.standard_normal((rows, cols), dtype=np.float32))
        return (values.view(np.uint32) >> 16).astype(np.uint16).view(np.uint8).reshape(rows, cols * 2)
    blocks = rng.integers(0, 256, size=(n_blocks, type_size), dtype=np.uint8)
    offset, count = _SCALE_FIELDS[qtype]
    scales = rng.uniform(0.001, 0.05, size=(n_blocks, count)).astype(np.float16)
    blocks[:, offset : offset + 2 * count] = scales.view(np.uint8)
    return blocks.reshape(rows, -1)


def write_kernel_blocks(path: Path, seed: int = SEED) -> None:
    """For each v1 type, KERNEL_ROWS random rows of KERNEL_COLS values (`<type>.raw`) and what
    gguf-py's numpy code dequantises them to (`<type>.f32`), plus a random activation row `x`."""
    rng = np.random.Generator(np.random.PCG64(seed + 1))
    w = gguf.GGUFWriter(str(path), "kernel-blocks")
    w.add_tensor("x", rng.standard_normal(KERNEL_COLS, dtype=np.float32))
    for qtype in KERNEL_TYPES:
        raw = random_blocks(rng, qtype, KERNEL_ROWS, KERNEL_COLS)
        w.add_tensor(f"{qtype.name}.raw", raw, raw_dtype=qtype)
        w.add_tensor(f"{qtype.name}.f32", gguf.quants.dequantize(raw, qtype).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def _tiny_bf16(path: Path) -> None:
    write_tiny_model(path, gguf.GGMLQuantizationType.BF16)


def _tiny_q8_0(path: Path) -> None:
    write_tiny_model(path, gguf.GGMLQuantizationType.Q8_0)


FILES: dict[str, Callable[[Path], None]] = {
    "tiny-qwen3-bf16.gguf": _tiny_bf16,
    "tiny-qwen3-q8_0.gguf": _tiny_q8_0,
    "kernel-blocks.gguf": write_kernel_blocks,
}


def write_all(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for name, write in FILES.items():
        write(out / name)
        written.append(out / name)
    return written
