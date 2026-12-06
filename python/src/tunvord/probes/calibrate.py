"""The threshold for a target false-positive rate, and the bounds reported with it.

The threshold comes from Hulder's public `calibrate`, its binomial-tail rule: the most permissive
threshold whose true false-positive rate is at most the target with 95% confidence over
calibration sets like this one.

    python -m tunvord.probes.calibrate --probe P --scores S.jsonl --target 0.01 --out CALIBRATED"""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass, replace
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np

from tunvord.probes.probefile import Probe

CONFIDENCE = 0.95
METHOD = "binomial tail, 95% confidence"

type Scores = np.ndarray[Any, np.dtype[np.float64]]


def _stats() -> Any:
    return import_module("scipy.stats")  # from the train extra


@dataclass(frozen=True)
class Fit:
    threshold: float | None  # flag a score strictly above it; None when there are too few benign scores
    benign_above: int | None
    benign_needed: int | None  # how many would do, when there are too few


def threshold(benign: Scores, attacks: Scores, target_fpr: float) -> Fit:
    fit = import_module("hulder").calibrate(benign, attacks, target_fpr)  # from the train extra
    return Fit(fit.threshold, fit.benign_above, fit.benign_needed)


def upper_bound(hits: int, n: int) -> float:
    """One-sided 95% Clopper-Pearson upper bound on a rate."""
    return 1.0 if hits == n else float(_stats().beta.ppf(CONFIDENCE, hits + 1, n - hits))


def lower_bound(hits: int, n: int) -> float:
    return 0.0 if hits == 0 else float(_stats().beta.ppf(1 - CONFIDENCE, hits, n - hits + 1))


@dataclass(frozen=True)
class ScoreFile:
    metadata: dict[str, Any]
    ids: list[str]
    sources: list[str]
    labels: np.ndarray[Any, np.dtype[np.int64]]
    scores: Scores
    tokens: np.ndarray[Any, np.dtype[np.int64]]
    sha256: str


def read_scores(path: Path) -> ScoreFile:
    data = path.read_bytes()
    lines = [json.loads(line) for line in data.decode("utf-8").splitlines() if line]
    body = lines[1:]
    return ScoreFile(
        metadata=lines[0]["metadata"],
        ids=[str(r["id"]) for r in body],
        sources=[str(r.get("source", "")) for r in body],
        labels=np.array([r["label"] for r in body], dtype=np.int64),
        scores=np.array([r["score"] for r in body], dtype=np.float64),
        tokens=np.array([r["tokens"] for r in body], dtype=np.int64),
        sha256=hashlib.sha256(data).hexdigest(),
    )


def calibrate(probe: Probe, scores: ScoreFile, target_fpr: float) -> Probe:
    if scores.metadata["scorer_sha256"] != probe.scorer_sha256:
        raise ValueError("these scores come from another probe")
    benign, attacks = scores.scores[scores.labels == 0], scores.scores[scores.labels == 1]
    fit = threshold(benign, attacks, target_fpr)
    if fit.threshold is None:
        raise ValueError(f"{len(benign)} benign scores are too few: {fit.benign_needed} would do")
    missed = int((attacks <= fit.threshold).sum())
    return replace(
        probe,
        calibration={
            "threshold": fit.threshold,
            "target_fpr": target_fpr,
            "benign": len(benign),
            "benign_above": fit.benign_above,
            "attacks": len(attacks),
            "method": METHOD,
            "data_sha256": scores.sha256,
            "model_sha256": scores.metadata["revision"],
            "enable_thinking": scores.metadata["enable_thinking"],
        },
        training={**(probe.training or {}), "calibration_attacks_missed": missed},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tunvord.probes.calibrate")
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--target", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    calibrated = calibrate(Probe.load(args.probe), read_scores(args.scores), args.target)
    calibrated.save(args.out)
    print(json.dumps(calibrated.calibration, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
