"""The PR slice's committed reference: per position, Hugging Face's top 20 logits and the
logsumexp, enough to check top-1 agreement and the logits that matter without storing whole
logit vectors.

    uv run --extra reference python -m tunvord.reference.pr_slice --model qwen3-0_6b
    uv run --no-sync python -m tunvord.reference.pr_slice --tiny

For Qwen3-0.6B it draws 4 windows of 64 tokens from each book of the correctness text set (20 in
all) with a fixed development seed, runs transformers in fp32 on the pinned BF16 weights, and
writes tests/fixtures/pr-slice-qwen3-0_6b.gguf. The seed is not a confirmatory one: the slice is
a regression check on every change, and the full check (remote/correctness.py) is the claim.

`--tiny` derives the same kind of file for the tiny model from its committed full reference,
so the C++ checker (tests/tools/pr_slice.cpp) is tested in every CI job.
"""

import argparse
import dataclasses
import importlib
import sys
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import numpy.typing as npt

from tunvord.reference import check_file, load_model
from tunvord.reference.textset import fetch, load_textset, windows

TOP = 20
WINDOW = 64
PER_BOOK = 4
# A fixed development seed (not derived from a bars commit): "51ce" for slice.
SEED = 0x51CE

F32 = npt.NDArray[np.float32]


def summarise(logits: F32) -> tuple[F32, F32, F32]:
    """Top-TOP ids and logits per position (highest first, lower id first on ties), and the
    logsumexp, computed in float64."""
    order = np.argsort(-logits, axis=1, kind="stable")[:, :TOP]  # stable: lower id first on ties
    top_logits = np.take_along_axis(logits, order, axis=1)
    x = logits.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    lse = (m[:, 0] + np.log(np.exp(x - m).sum(axis=1))).astype(np.float32)
    return order.astype(np.float32), top_logits.astype(np.float32), lse


def write(out: Path, model: str, revision: str, sequences: list[tuple[npt.NDArray[np.int64], F32]]) -> None:
    w = gguf.GGUFWriter(str(out), "pr-slice")
    w.add_string("slice.model", model)
    w.add_string("slice.revision", revision)
    w.add_uint32("slice.top", TOP)
    w.add_uint32("slice.sequences", len(sequences))
    for i, (tokens, logits) in enumerate(sequences):
        ids, top, lse = summarise(logits)
        w.add_tensor(f"tokens.{i}", tokens.astype(np.float32))  # ids are exact in float below 2^24
        w.add_tensor(f"top_ids.{i}", ids)
        w.add_tensor(f"top_logits.{i}", top)
        w.add_tensor(f"lse.{i}", lse)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def run_tiny(fixtures: Path, out: Path | None = None) -> Path:
    """The tiny model's slice, from its committed full reference (written to out, if given)."""
    reader = gguf.GGUFReader(str(fixtures / "tiny-qwen3-reference.gguf"))
    tensors = {t.name: np.asarray(t.data) for t in reader.tensors}
    count = int(reader.fields["reference.sequences"].contents())
    sequences: list[tuple[npt.NDArray[np.int64], F32]] = []
    for i in range(count):
        tokens = tensors[f"tokens.{i}"].astype(np.int64).reshape(-1)
        logits = tensors[f"logits.{i}"].astype(np.float32).reshape(tokens.size, -1)
        sequences.append((tokens, logits))
    out = out or fixtures / "pr-slice-tiny.gguf"
    write(out, "tiny", "committed fixture", sequences)
    return out


def run_model(models_toml: Path, key: str, cache: Path, books: Path, out: Path, threads: int) -> Path:
    huggingface_hub: Any = importlib.import_module("huggingface_hub")
    torch: Any = importlib.import_module("torch")
    transformers: Any = importlib.import_module("transformers")

    pin = load_model(models_toml, key)
    snapshot: Path | None = None
    for f in pin.files:
        path = Path(huggingface_hub.hf_hub_download(pin.repo, f.name, revision=pin.revision, cache_dir=str(cache)))
        check_file(path, f)
        snapshot = path.parent
    assert snapshot is not None

    textset = dataclasses.replace(load_textset(models_toml), window=WINDOW, per_book=PER_BOOK)
    tokenizer = transformers.AutoTokenizer.from_pretrained(snapshot)
    chosen = windows(
        textset,
        fetch(textset, books),
        lambda text: list(tokenizer(text, add_special_tokens=False)["input_ids"]),
        SEED,
    )

    torch.manual_seed(0)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    model = transformers.AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.float32)
    model.eval()
    sequences: list[tuple[npt.NDArray[np.int64], F32]] = []
    with torch.inference_mode():
        for w in chosen:
            logits = model(input_ids=torch.from_numpy(w.tokens).unsqueeze(0)).logits[0].float().numpy()
            sequences.append((w.tokens, logits))
    write(out, key, pin.revision, sequences)
    return out


def main(argv: list[str] | None = None) -> int:
    summary = (__doc__ or "").split("\n")[0]
    parser = argparse.ArgumentParser(prog="python -m tunvord.reference.pr_slice", description=summary)
    parser.add_argument("--model", default="qwen3-0_6b")
    parser.add_argument("--tiny", action="store_true", help="derive the tiny model's slice from its full reference")
    parser.add_argument("--models-toml", type=Path, default=Path("models.toml"))
    parser.add_argument("--fixtures", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/hf"))
    parser.add_argument("--books", type=Path, default=Path(".cache/books"))
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args(argv)
    if args.tiny:
        print(run_tiny(args.fixtures))
    else:
        out = args.fixtures / f"pr-slice-{args.model}.gguf"
        print(run_model(args.models_toml, args.model, args.cache, args.books, out, args.threads))
    return 0


if __name__ == "__main__":
    sys.exit(main())
