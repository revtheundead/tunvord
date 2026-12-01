"""The correctness check: the engine's teacher-forced logits and residuals against Hugging Face's.

    python -m tunvord.correctness tokens --reference .cache/reference/qwen3-0_6b --out tokens.gguf
    teacher_forced MODEL.gguf tokens.gguf engine.bin          (the C++ tool, built with the tests)
    python -m tunvord.correctness compare --reference .cache/reference/qwen3-0_6b \\
        --model MODEL.gguf --engine engine.bin

The bars, which the engine's F32 compute on BF16 weights must meet against transformers' fp32 on
the same weights:
- the top token agrees wherever the reference's top logit leads the second by at least 1e-3
  (closer positions are near-ties, where summation order alone can flip the order; they are
  reported, not failed);
- no logit differs by more than 0.05;
- every layer's residual stream has cosine similarity at least 0.99999 with the reference's.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import numpy.typing as npt

F32 = npt.NDArray[np.float32]

NEAR_TIE = 1e-3
MAX_LOGIT_DIFF = 0.05
MIN_COSINE = 0.99999


@dataclass
class Report:
    positions: int = 0
    near_ties: int = 0
    top1_misses: list[str] = field(default_factory=list[str])
    near_tie_flips: int = 0
    max_logit_diff: float = 0.0
    min_cosine: float = 1.0
    min_cosine_at: str = ""

    @property
    def passed(self) -> bool:
        return not self.top1_misses and self.max_logit_diff <= MAX_LOGIT_DIFF and self.min_cosine >= MIN_COSINE

    def merge(self, other: Report) -> None:
        """Adds another report's positions, as when shards of one run are combined."""
        self.positions += other.positions
        self.near_ties += other.near_ties
        self.top1_misses.extend(other.top1_misses)
        self.near_tie_flips += other.near_tie_flips
        self.max_logit_diff = max(self.max_logit_diff, other.max_logit_diff)
        if other.min_cosine < self.min_cosine:
            self.min_cosine, self.min_cosine_at = other.min_cosine, other.min_cosine_at


@dataclass(frozen=True)
class FinalNorm:
    """The model's final RMSNorm, which transformers applies to its last hidden state."""

    weight: npt.NDArray[np.float32]
    eps: float

    @staticmethod
    def read(model: Path) -> FinalNorm:
        reader = gguf.GGUFReader(str(model))
        arch = str(bytes(reader.fields["general.architecture"].parts[-1]), "utf-8")
        eps = float(reader.fields[f"{arch}.attention.layer_norm_rms_epsilon"].parts[-1][0])
        norm = next(t for t in reader.tensors if t.name == "output_norm.weight")
        return FinalNorm(np.asarray(norm.data, dtype=np.float32), eps)


def compare_sequence(
    report: Report,
    label: str,
    logits_ref: npt.NDArray[np.float32],
    hidden_ref: npt.NDArray[np.float32],
    logits: npt.NDArray[np.float32],
    residuals: npt.NDArray[np.float32],
    norm: FinalNorm,
) -> None:
    """Adds one sequence to the report: logits [position, vocab] against the reference's, and the
    residual after each layer [layer, position, hidden] against hidden[layer + 1]."""
    n = logits_ref.shape[0]
    top2 = np.sort(logits_ref, axis=-1)[:, -2:]
    margins = top2[:, 1] - top2[:, 0]
    agree = np.argmax(logits, axis=-1) == np.argmax(logits_ref, axis=-1)
    for p in range(n):
        report.positions += 1
        if margins[p] < NEAR_TIE:
            report.near_ties += 1
            report.near_tie_flips += int(not agree[p])
        elif not agree[p]:
            report.top1_misses.append(f"{label} position {p} (margin {margins[p]:.4g})")
    report.max_logit_diff = max(report.max_logit_diff, float(np.max(np.abs(logits - logits_ref))))
    layers = residuals.shape[0]
    # hidden[l + 1] is the residual after layer l, except the last, which comes after the final norm.
    for layer in range(layers):
        mine = residuals[layer]
        if layer == layers - 1:
            mine = _final_norm(mine, norm.weight, norm.eps)
        cos = _cosines(mine, hidden_ref[layer + 1])
        worst = int(np.argmin(cos))
        if cos[worst] < report.min_cosine:
            report.min_cosine = float(cos[worst])
            report.min_cosine_at = f"{label} layer {layer} position {worst}"


def read_engine_output(
    path: Path, n: int, vocab: int, layers: int, hidden: int
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """One sequence's logits and residuals from teacher_forced's raw float32 output."""
    out = np.fromfile(path, dtype=np.float32)
    if out.size != n * vocab + layers * n * hidden:
        raise SystemExit(f"{path} holds {out.size} floats, expected {n * vocab + layers * n * hidden}")
    return out[: n * vocab].reshape(n, vocab), out[n * vocab :].reshape(layers, n, hidden)


def load_file(path: str) -> dict[str, npt.NDArray[Any]]:
    # safetensors' signature is only partly typed, so it is called through Any at this boundary.
    module: Any = importlib.import_module("safetensors.numpy")
    return dict(module.load_file(path))


def sequences(reference: dict[str, npt.NDArray[np.generic]]) -> int:
    return sum(1 for k in reference if k.startswith("tokens."))


def write_token_file(out: Path, token_sequences: list[npt.NDArray[np.int64]]) -> None:
    """Token sequences as the F32 GGUF the C++ tool reads (ids are exact in float below 2^24)."""
    w = gguf.GGUFWriter(str(out), "reference")
    w.add_uint32("reference.sequences", len(token_sequences))
    for i, ids in enumerate(token_sequences):
        w.add_tensor(f"tokens.{i}", ids.astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def write_tokens(reference_dir: Path, out: Path) -> None:
    """The reference's token ids as an F32 GGUF the C++ tool reads."""
    ref = load_file(str(reference_dir / "reference.safetensors"))
    write_token_file(out, [ref[f"tokens.{i}"] for i in range(sequences(ref))])


def _final_norm(x: F32, weight: F32, eps: float) -> F32:
    scale = 1.0 / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + eps)
    return (x * scale * weight).astype(np.float32)


def _cosines(a: F32, b: F32) -> npt.NDArray[np.float64]:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return np.sum(a64 * b64, axis=-1) / np.sqrt(np.sum(a64 * a64, axis=-1) * np.sum(b64 * b64, axis=-1))


def compare(reference_dir: Path, model: Path, engine: Path) -> Report:
    ref = load_file(str(reference_dir / "reference.safetensors"))
    norm = FinalNorm.read(model)
    out = np.fromfile(engine, dtype=np.float32)
    offset = 0
    report = Report()
    for i in range(sequences(ref)):
        logits_ref = ref[f"logits.{i}"].astype(np.float32)
        hidden_ref = ref[f"hidden.{i}"].astype(np.float32)
        n, vocab = logits_ref.shape
        layers, hidden = hidden_ref.shape[0] - 1, hidden_ref.shape[2]
        logits = out[offset : offset + n * vocab].reshape(n, vocab)
        offset += n * vocab
        residuals = out[offset : offset + layers * n * hidden].reshape(layers, n, hidden)
        offset += layers * n * hidden
        compare_sequence(report, f"sequence {i}", logits_ref, hidden_ref, logits, residuals, norm)
    if offset != out.size:
        raise SystemExit(f"{engine} holds {out.size} floats, the reference needs {offset}")
    return report


def merge_parts(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """One run's summary from the summaries of its parts (remote/correctness.py, --part k --of n).

    The parts must be the same run: one model, bars commit, seed, engine and split, with every
    part present once. Positions and counts add up, the worst logit difference and cosine are
    the worst of the parts, and costs and times add.
    """
    if not parts:
        raise ValueError("no parts to merge")
    first = parts[0]
    for key in ("model", "bars_commit", "seed", "engine_commit", "engine_sha256", "of", "windows_total"):
        values = {json.dumps(p.get(key)) for p in parts}
        if len(values) != 1:
            raise ValueError(f"the parts differ in {key}: {sorted(values)}")
    of = int(first["of"])
    if sorted(int(p["part"]) for p in parts) != list(range(1, of + 1)):
        raise ValueError(f"expected parts 1 to {of} once each, got {sorted(int(p['part']) for p in parts)}")
    if sum(int(p["windows"]) for p in parts) != int(first["windows_total"]):
        raise ValueError("the parts' windows don't add up to the whole text set")
    fields = {f.name for f in dataclasses.fields(Report)}
    report = Report()
    for p in parts:
        report.merge(Report(**{k: v for k, v in p.items() if k in fields}))
    merged: dict[str, Any] = {**asdict(report), "passed": report.passed}
    for key in ("model", "bars_commit", "seed", "engine_commit", "engine_sha256", "versions"):
        merged[key] = first.get(key)
    merged["windows"] = int(first["windows_total"])
    merged["parts"] = [
        {
            "part": p["part"],
            "of": of,
            "windows": p["windows"],
            "passed": p["passed"],
            "modal": p.get("modal", {}),
        }
        for p in sorted(parts, key=lambda p: int(p["part"]))
    ]
    merged["estimated_cost_usd"] = round(sum(float(p.get("modal", {}).get("estimated_cost_usd", 0)) for p in parts), 2)
    return merged


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tunvord.correctness", description=(__doc__ or "").split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    tokens = sub.add_parser("tokens", help="write the reference's token ids for the C++ tool")
    tokens.add_argument("--reference", type=Path, required=True)
    tokens.add_argument("--out", type=Path, required=True)
    cmp = sub.add_parser("compare", help="check the C++ tool's output against the bars")
    cmp.add_argument("--reference", type=Path, required=True)
    cmp.add_argument("--model", type=Path, required=True)
    cmp.add_argument("--engine", type=Path, required=True)
    cmp.add_argument("--json", type=Path, help="also write the report here")
    mrg = sub.add_parser("merge", help="merge the parts of a run split across days")
    mrg.add_argument("parts", type=Path, nargs="+")
    mrg.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "merge":
        merged = merge_parts([json.loads(p.read_text(encoding="utf-8")) for p in args.parts])
        text = json.dumps(merged, indent=2)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0 if merged["passed"] else 1
    if args.command == "tokens":
        write_tokens(args.reference, args.out)
        return 0
    report = compare(args.reference, args.model, args.engine)
    summary = {**asdict(report), "passed": report.passed}
    text = json.dumps(summary, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
