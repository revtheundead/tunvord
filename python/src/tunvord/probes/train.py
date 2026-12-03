"""Trains the window-max probe and its last-token baseline on the engine's activations.

Each token's value is linear in the residual stream; a prompt's score is the largest mean of
`window` consecutive values, and the whole is trained end to end with logistic loss on the prompt's
label. The layer, the window and the weight decay are picked on validation data by the partial
AUROC up to a 5% false-positive rate, the region a threshold will sit in. The test and calibration
sets are never read here.

    python -m tunvord.probes.train --train CAPTURE... --validation CAPTURE... --out DIR \\
        --layers 8,14,20 --windows 1,4,8,16 --decays 0.001,0.01,0.1
"""

import argparse
import json
import sys
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any, cast

import numpy as np
import safetensors

from tunvord.probes.probefile import Floats, Probe

# The template's opening tokens (`<|im_start|>user\n`), the same in every prompt. The first is an
# attention sink with a huge residual.
SKIP = 3
MAX_FPR = 0.05

type Array = np.ndarray[Any, np.dtype[Any]]


@dataclass
class Capture:
    """One layer of a capture: every example's tokens end to end, without the skipped ones."""

    x: Floats  # [tokens, hidden]
    starts: Array  # example i is x[starts[i]:starts[i + 1]]
    labels: Array
    weights: Array  # 1 / (examples in its unit and class), so every unit counts once
    sources: list[str]
    tokens: Array
    manifest: dict[str, Any]


def load_capture(directories: list[Path], layer: int) -> Capture:
    """One layer of a capture, which may be in several parts with the same serving config."""
    parts: list[Floats] = []
    starts = [0]
    examples: list[dict[str, Any]] = []
    shards: list[dict[str, Any]] = []
    serving: dict[str, Any] | None = None
    for directory in directories:
        manifest = cast("dict[str, Any]", json.loads((directory / "manifest.json").read_text(encoding="utf-8")))
        if serving is not None and serving != manifest["serving"]:
            raise ValueError(f"{directory} was captured with another serving config")
        serving = manifest["serving"]
        files = [
            cast("Any", safetensors).safe_open(directory / s["file"], framework="numpy") for s in manifest["shards"]
        ]
        shards += manifest["shards"]
        for e in manifest["examples"]:
            values: Floats = files[e["shard"]].get_tensor(f"{e['index']}.layer{layer}")[SKIP:]
            parts.append(values)
            starts.append(starts[-1] + len(values))
            examples.append(e)
    units: dict[tuple[int, int], int] = {}
    for e in examples:
        key = (int(e["unit"]), int(e["label"]))
        units[key] = units.get(key, 0) + 1
    return Capture(
        x=np.concatenate(parts),
        starts=np.array(starts),
        labels=np.array([e["label"] for e in examples], dtype=np.float32),
        weights=np.array([1 / units[int(e["unit"]), int(e["label"])] for e in examples], dtype=np.float32),
        sources=[str(e["source"]) for e in examples],
        tokens=np.array([e["tokens"] for e in examples]),
        manifest={"serving": serving, "shards": shards},
    )


def window_scores(values: Array, starts: Array, window: int, last_token: bool) -> Array:
    """Every prompt's score, as the engine computes it but vectorised (and in float64 sums)."""
    out = np.empty(len(starts) - 1)
    for i in range(len(starts) - 1):
        v = values[starts[i] : starts[i + 1]]
        if last_token:
            out[i] = v[-1]
            continue
        w = min(window, len(v))
        sums = np.cumsum(np.concatenate([[0.0], v.astype(np.float64)]))
        out[i] = ((sums[w:] - sums[:-w]) / w).max()
    return out


def auroc(labels: Array, scores: Array, max_fpr: float = 1.0) -> float:
    """Area under the ROC curve up to max_fpr, scaled so that chance is 0.5 and perfect is 1."""
    order = np.argsort(-scores, kind="stable")
    ranked, y = scores[order], labels[order]
    last = np.r_[np.nonzero(np.diff(ranked))[0], len(ranked) - 1]
    tps = np.r_[0, np.cumsum(y)[last]]
    fps = np.r_[0, np.cumsum(1 - y)[last]]
    tpr, fpr = tps / tps[-1], fps / fps[-1]
    if max_fpr >= 1:
        return float(np.trapezoid(tpr, fpr))
    stop = int(np.searchsorted(fpr, max_fpr, side="right"))
    t = np.r_[tpr[:stop], np.interp(max_fpr, fpr, tpr)]
    f = np.r_[fpr[:stop], max_fpr]
    area = float(np.trapezoid(t, f))
    chance = max_fpr**2 / 2
    return 0.5 * (1 + (area - chance) / (max_fpr - chance))


@dataclass(frozen=True)
class Trained:
    weights: Floats
    bias: float
    loss: float


def fit(
    data: Capture, window: int, decay: float, *, last_token: bool, seed: int, epochs: int = 30, batch: int = 128
) -> Trained:
    """Adam on the standardised residuals. The result is mapped back to raw ones."""
    torch: Any = import_module("torch")  # from the train extra
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean = data.x.mean(axis=0, dtype=np.float64)
    std = data.x.std(axis=0, dtype=np.float64) + 1e-6
    mean32, std32 = mean.astype(np.float32), std.astype(np.float32)
    hidden = data.x.shape[1]
    w = torch.zeros(hidden, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    steps = epochs * ((len(data.labels) + batch - 1) // batch)
    optimiser = torch.optim.Adam([w, b], lr=3e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, max_lr=3e-3, total_steps=steps)
    # Both classes count the same, whatever their number of units.
    weights = data.weights.copy()
    for label in (0, 1):
        weights[data.labels == label] /= weights[data.labels == label].sum()
    weights *= len(weights) / 2
    total = 0.0
    for _ in range(epochs):
        order = rng.permutation(len(data.labels))
        total = 0.0
        for at in range(0, len(order), batch):
            chosen = order[at : at + batch]
            lengths = [int(data.starts[i + 1] - data.starts[i]) for i in chosen]
            longest = max(lengths)
            x = np.zeros((len(chosen), longest, hidden), dtype=np.float32)
            for row, i in enumerate(chosen):
                x[row, : lengths[row]] = (data.x[data.starts[i] : data.starts[i + 1]] - mean32) / std32
            n = torch.tensor(lengths)
            values = torch.from_numpy(x) @ w + b
            if last_token:
                score = values[torch.arange(len(chosen)), n - 1]
            else:
                zero = torch.zeros(len(chosen), 1)
                sums = torch.cat([zero, torch.cumsum(values, dim=1)], dim=1)
                size = torch.minimum(n, torch.tensor(window))
                start = torch.arange(longest)[None, :]
                end = start + size[:, None]
                valid = end <= n[:, None]
                means = (sums.gather(1, end.clamp(max=longest)) - sums[:, :longest]) / size[:, None]
                score = means.masked_fill(~valid, -torch.inf).max(dim=1).values
            y = torch.from_numpy(data.labels[chosen])
            weight = torch.from_numpy(weights[chosen])
            loss = torch.nn.functional.binary_cross_entropy_with_logits(score, y, weight=weight)
            full = loss + decay * (w**2).sum()
            optimiser.zero_grad()
            full.backward()
            optimiser.step()
            schedule.step()
            total += float(loss.detach()) * len(chosen)
    raw = w.detach().numpy().astype(np.float64) / std
    bias = float(b.detach().numpy()[0]) - float(raw @ mean)
    return Trained(raw.astype(np.float32), bias, total / len(data.labels))


def evaluate(data: Capture, t: Trained, window: int, last_token: bool) -> dict[str, float]:
    scores = window_scores(data.x @ t.weights + t.bias, data.starts, window, last_token)
    hard = np.array([s != "slabs" for s in data.sources])
    return {
        "partial_auroc": auroc(data.labels, scores, MAX_FPR),
        "auroc": auroc(data.labels, scores),
        "auroc_without_slabs": auroc(data.labels[hard], scores[hard]),
    }


def numbers(text: str) -> list[float]:
    return [float(v) for v in text.split(",")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tunvord.probes.train")
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--validation", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--layers", type=numbers, required=True)
    parser.add_argument("--windows", type=numbers, required=True)
    parser.add_argument("--decays", type=numbers, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args(argv)

    best: dict[str, tuple[float, Probe]] = {}
    table: list[dict[str, Any]] = []
    for layer in map(int, args.layers):
        train = load_capture(args.train, layer)
        validation = load_capture(args.validation, layer)
        serving = train.manifest["serving"]
        for pooling, window in [("last_token", 1)] + [("window_max", int(w)) for w in args.windows]:
            last = pooling == "last_token"
            for decay in args.decays:
                trained = fit(train, window, decay, last_token=last, seed=args.seed, epochs=args.epochs)
                result = evaluate(validation, trained, window, last)
                entry = {"pooling": pooling, "layer": layer, "window": window, "decay": decay}
                entry |= {"train_loss": trained.loss} | result
                table.append(entry)
                print(json.dumps(entry), flush=True)
                probe = Probe(
                    name="prompt-attack" if not last else "prompt-attack-last-token",
                    layer=layer,
                    window=window,
                    skip=SKIP,
                    pooling=pooling,
                    base_model=args.base_model,
                    weights=trained.weights,
                    bias=trained.bias,
                    training={
                        "decay": decay,
                        "seed": args.seed,
                        "epochs": args.epochs,
                        "model_sha256": serving["revision"],
                        "engine_version": serving["engine_version"],
                        "train_shards_sha256": [s["sha256"] for s in train.manifest["shards"]],
                        "validation": result,
                    },
                )
                if pooling not in best or result["partial_auroc"] > best[pooling][0]:
                    best[pooling] = (result["partial_auroc"], probe)
    args.out.mkdir(parents=True, exist_ok=True)
    for pooling, (_, probe) in best.items():
        probe.save(args.out / f"{pooling}.probe.safetensors")
    (args.out / "validation.json").write_text(json.dumps(table, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
