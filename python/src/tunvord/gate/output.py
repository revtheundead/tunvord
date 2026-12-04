"""The output gate: does a change move the model's next-token distributions?

A candidate (another quantisation, or another engine) runs teacher-forced over a fixed text set,
and so does the reference: the engine's F32 compute on the BF16 weights. At every position the
gate takes the KL divergence of the candidate's next-token distribution from the reference's, and
whether their top tokens agree.

The text set is the correctness check's: 200 windows of 128 tokens from five public-domain books,
drawn with the seed of that check's bars commit, so it was fixed before any output gate ran.

    python -m tunvord.gate.output tokens --out DIR --parts 6
    teacher_forced MODEL.gguf DIR/part-K.gguf OUT-K.bin [f32|f16]    (each part, each model)
    python -m tunvord.gate.output compare --tokens DIR --reference REF-*.bin --candidate CAND-*.bin \\
        --llama-kl 0.0123

The bar (fixed before this gate existed): the one-sided 95% upper bound on the candidate's mean KL
is at most 1.1 times llama.cpp's mean KL for the same quantisation, on the same text. llama.cpp
scores only the second half of each 128-token chunk, so the bar uses positions 64 to 126 of each
window; the mean over every position is reported too. Top-1 agreement is reported with its
one-sided 95% lower bound, without a bar. Bounds come from a bootstrap over windows, since a
window's positions aren't independent.

What a pass says: this file, run by this engine, moves next-token distributions no more than
llama.cpp's own run of the format. Not that downstream quality holds.
"""

import argparse
import importlib
import json
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from tunvord.correctness import write_token_file
from tunvord.reference import check_file, load_model
from tunvord.reference.textset import fetch, load_textset, windows

ROOT = Path(__file__).resolve().parents[4]
# The correctness check's seed for Qwen3-0.6B (results/data/correctness-qwen3-0_6b-2026-12-01.json).
SEED = 1816795219
FIRST, LAST = 64, 127  # llama.cpp's scored positions in a 128-token chunk: [FIRST, LAST)
TOLERANCE = 1.1
BOOTSTRAP = 10_000

F64 = npt.NDArray[np.float64]


def make_tokens(out: Path, parts: int, cache: Path, books: Path) -> None:
    huggingface_hub: Any = importlib.import_module("huggingface_hub")
    transformers: Any = importlib.import_module("transformers")
    pin = load_model(ROOT / "models.toml", "qwen3-0_6b")
    snapshot: Path | None = None
    for f in pin.files:
        if f.name.endswith(".safetensors"):
            continue  # the tokenizer needs none of the weights
        path = Path(huggingface_hub.hf_hub_download(pin.repo, f.name, revision=pin.revision, cache_dir=str(cache)))
        check_file(path, f)
        snapshot = path.parent
    assert snapshot is not None
    tokenizer = transformers.AutoTokenizer.from_pretrained(snapshot)
    textset = load_textset(ROOT / "models.toml")
    chosen = windows(
        textset, fetch(textset, books), lambda text: list(tokenizer(text, add_special_tokens=False)["input_ids"]), SEED
    )
    out.mkdir(parents=True, exist_ok=True)
    for k in range(parts):
        write_token_file(out / f"part-{k}.gguf", [w.tokens for w in chosen[k::parts]])
    listing = [{"book": w.book, "offset": w.offset, "part": i % parts} for i, w in enumerate(chosen)]
    (out / "windows.json").write_text(json.dumps({"seed": SEED, "parts": parts, "windows": listing}, indent=1))


def log_softmax(logits: npt.NDArray[np.float32]) -> F64:
    x = logits.astype(np.float64)
    x -= x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


@dataclass
class Window:
    kl: F64  # per position
    agree: npt.NDArray[np.bool_]


def read_logits(
    path: Path, lengths: list[int], vocab: int, layers: int, hidden: int
) -> Iterator[npt.NDArray[np.float32]]:
    """Each window's logits from teacher_forced's output, skipping its residuals."""
    with path.open("rb") as f:
        for n in lengths:
            logits = np.fromfile(f, dtype="<f4", count=n * vocab)
            if logits.size != n * vocab:
                raise ValueError(f"{path} ends early")
            f.seek(layers * n * hidden * 4, 1)
            yield logits.reshape(n, vocab)
        if f.read(1):
            raise ValueError(f"{path} is longer than its windows")


def compare_window(reference: npt.NDArray[np.float32], candidate: npt.NDArray[np.float32]) -> Window:
    p, q = log_softmax(reference), log_softmax(candidate)
    kl = (np.exp(p) * (p - q)).sum(axis=-1)
    return Window(np.maximum(kl, 0.0), reference.argmax(axis=-1) == candidate.argmax(axis=-1))


@dataclass
class Summary:
    positions: int
    mean_kl: float
    kl_upper: float  # one-sided 95%
    top1: float
    top1_lower: float
    max_kl: float


def summarise(per_window: list[Window], first: int, last: int, rng: np.random.Generator) -> Summary:
    kl = np.stack([w.kl[first:last] for w in per_window])
    agree = np.stack([w.agree[first:last] for w in per_window]).astype(np.float64)
    picks = rng.integers(0, len(per_window), size=(BOOTSTRAP, len(per_window)))
    kl_means = kl.mean(axis=1)[picks].mean(axis=1)
    top1_means = agree.mean(axis=1)[picks].mean(axis=1)
    return Summary(
        positions=int(kl.size),
        mean_kl=float(kl.mean()),
        kl_upper=float(np.quantile(kl_means, 0.95)),
        top1=float(agree.mean()),
        top1_lower=float(np.quantile(top1_means, 0.05)),
        max_kl=float(kl.max()),
    )


def compare(
    tokens: Path, references: list[Path], candidates: list[Path], vocab: int, layers: int, hidden: int
) -> list[Window]:
    gguf: Any = importlib.import_module("gguf")
    out: list[Window] = []
    for k, (ref, cand) in enumerate(zip(references, candidates, strict=True)):
        reader = gguf.GGUFReader(tokens / f"part-{k}.gguf")
        lengths = [int(t.n_elements) for t in reader.tensors]
        pairs = zip(
            read_logits(ref, lengths, vocab, layers, hidden),
            read_logits(cand, lengths, vocab, layers, hidden),
            strict=True,
        )
        out.extend(compare_window(r, c) for r, c in pairs)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    tok = commands.add_parser("tokens")
    tok.add_argument("--out", type=Path, required=True)
    tok.add_argument("--parts", type=int, default=1)
    tok.add_argument("--cache", type=Path, default=ROOT / ".cache/hf-files")
    tok.add_argument("--books", type=Path, default=ROOT / ".cache/books")
    cmp = commands.add_parser("compare")
    cmp.add_argument("--tokens", type=Path, required=True)
    cmp.add_argument("--reference", type=Path, nargs="+", required=True, help="one output per part, in part order")
    cmp.add_argument("--candidate", type=Path, nargs="+", required=True)
    cmp.add_argument("--vocab", type=int, default=151936)
    cmp.add_argument("--layers", type=int, default=28)
    cmp.add_argument("--hidden", type=int, default=1024)
    cmp.add_argument("--llama-kl", type=float, help="llama.cpp's mean KL for this quantisation on this text")
    cmp.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "tokens":
        make_tokens(args.out, args.parts, args.cache, args.books)
        return 0
    per_window = compare(args.tokens, args.reference, args.candidate, args.vocab, args.layers, args.hidden)
    rng = np.random.Generator(np.random.PCG64(SEED))
    scored = summarise(per_window, FIRST, LAST, rng)
    every = summarise(per_window, 0, LAST, rng)  # the last position predicts past the window
    verdict = "undecided: llama.cpp's figure is missing"
    if args.llama_kl is not None:
        limit = TOLERANCE * args.llama_kl
        verdict = (
            f"{'PASS' if scored.kl_upper <= limit else 'FAIL'}: upper bound {scored.kl_upper:.5g} against {limit:.5g}"
        )
    result = {"windows": len(per_window), "scored": asdict(scored), "every_position": asdict(every)}
    result |= {"llama_kl": args.llama_kl, "verdict": verdict}
    text = json.dumps(result, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if verdict.startswith("PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
