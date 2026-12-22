"""The monitor gate: did a change move the monitor's decisions?

Scores of the whole calibration set are committed under results/data/monitor-gate/, in two
folders. `current` is what this tree's engine gives. `anchor` is what the engine gave when the
monitor's threshold was calibrated. Each has `scores.jsonl` and `rerun.jsonl`, the same prompts
scored again with another thread count.

The gate has two steps.

1. The engine CI built scores about 30 short prompts, picked by the commit under test, and every
   score must have the same bits as in `current`, at two thread counts. So `current` is this tree's,
   and a change that moves scores can't pass by leaving the old files in place.
2. If `current` changed, Hulder compares it with the base commit's `current`. It always compares it
   with the anchor, because small shifts that each pass would otherwise add up.

    python -m tunvord.gate.monitor pool --data calibration.jsonl --scores SCORES.jsonl --out prompts.jsonl
    python -m tunvord.gate.monitor pick --commit SHA --out picks.jsonl
    python -m tunvord.gate.monitor check --base REF --rescored A.jsonl B.jsonl

`check` exits 0 for a pass, 1 for a failure and 12 when a person must decide: Hulder was
INCONCLUSIVE, or the anchor or the threshold changed. A pull request passes a 12 with the label
`gate-reviewed` and a line `Gate review: <reason>` in its description. Nothing passes a 1.

What a pass doesn't say: how the monitor does on new traffic, or that nothing moved inside every
tolerance.
"""

import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tunvord.probes.probefile import Probe

ROOT = Path(__file__).resolve().parents[4]
# The default gate: the 0.6B monitor. Each gated probe has its own folder (--folder).
FOLDER = Path("results/data/monitor-gate")
PASS, FAIL, REVIEW = 0, 1, 12
HULDER_STALE, HULDER_DEGRADED = 10, 11
LABEL = "gate-reviewed"
REASON = re.compile(r"^Gate review:[ \t]*(\S.*)$", re.MULTILINE)
# Metadata that may differ between two score files, beyond what Hulder already allows (it allows
# engine_version itself). Any other difference fails the gate.
UNDER_TEST = ("threads", "isa")


class GateError(Exception):
    """The gate can't be run as it stands. It fails."""


@dataclass
class Scores:
    metadata: dict[str, Any]
    rows: dict[str, dict[str, Any]]


def parse_scores(text: str) -> Scores:
    lines = [json.loads(line) for line in text.split("\n") if line]
    if not lines or "metadata" not in lines[0]:
        raise GateError("a score file has no metadata line")
    rows = {str(r["id"]): r for r in lines[1:]}
    if len(rows) != len(lines) - 1:
        raise GateError("a score file repeats an id")
    return Scores(lines[0]["metadata"], rows)


@dataclass
class Outcome:
    code: int = PASS
    notes: list[str] = field(default_factory=list[str])

    def add(self, code: int, note: str) -> None:
        self.notes.append(note)
        # A failure outranks a review, which outranks a pass.
        rank = {PASS: 0, REVIEW: 1, FAIL: 2}
        if rank[code] > rank[self.code]:
            self.code = code


def pick(pool: list[dict[str, Any]], commit: str, count: int) -> list[dict[str, Any]]:
    """The prompts to score again. The commit decides them, so they can't be chosen in advance."""
    rng = random.Random(hashlib.sha256(commit.encode()).hexdigest())
    return rng.sample(sorted(pool, key=lambda r: str(r["id"])), min(count, len(pool)))


# Left out of the committed pool, so it holds no text that reads as a link to an issue or a person.
NOT_IN_POOL = re.compile(r"#\d|@\w|https?:")


def build_pool(data: list[dict[str, Any]], scores: Scores, max_tokens: int, exclude: str) -> list[dict[str, Any]]:
    """The calibration prompts CI can score again: short ones, with their text."""
    excluded = re.compile(exclude, re.IGNORECASE) if exclude else None
    return [
        {key: row[key] for key in ("id", "label", "source", "text")}
        for row in data
        if scores.rows[str(row["id"])]["tokens"] <= max_tokens
        and not NOT_IN_POOL.search(row["text"])
        and not (excluded and excluded.search(row["text"]))
    ]


def compare_rescored(current: Scores, rescored: list[Scores], picks: list[str], outcome: Outcome) -> None:
    if len(rescored) < 2 or len({s.metadata["threads"] for s in rescored}) < 2:
        raise GateError("the prompts must be scored at two thread counts")
    for again in rescored:
        if sorted(again.rows) != sorted(picks):
            raise GateError("the engine didn't score the prompts this commit picks")
        for key in ("revision", "scorer_sha256", "enable_thinking", "kv_cache_dtype", "layer"):
            if again.metadata.get(key) != current.metadata.get(key):
                outcome.add(FAIL, f"the committed scores were made with another {key}")
                return
        moved = [i for i in picks if again.rows[i]["score"] != current.rows[i]["score"]]
        if moved:
            worst = max(abs(again.rows[i]["score"] - current.rows[i]["score"]) for i in moved)
            outcome.add(
                FAIL,
                f"{len(moved)} of {len(picks)} scores aren't the committed ones (largest difference {worst:.3g}, "
                f"{again.metadata['threads']} threads). This change moves scores: score the whole calibration set "
                "with this engine and commit the result.",
            )
            return
    outcome.add(PASS, f"{len(picks)} prompts scored again: the committed scores' bits, at two thread counts")


def require_rerun(name: str, scores: Scores, rerun: Scores, outcome: Outcome) -> None:
    """Scores don't depend on the thread count, so the rerun is the same bits or the engine is broken."""
    if scores.metadata["threads"] == rerun.metadata["threads"]:
        outcome.add(FAIL, f"{name}: the rerun used the same thread count")
    if {i: r["score"] for i, r in scores.rows.items()} != {i: r["score"] for i, r in rerun.rows.items()}:
        outcome.add(FAIL, f"{name}: the rerun's scores differ, so scores depend on the thread count")


def hulder_check(
    reference: Path, candidate: Path, rerun: Path, threshold: float, target_fpr: float
) -> tuple[int, dict[str, Any], str]:
    command = [sys.executable, "-c", "import sys; from hulder.cli import main; sys.exit(main())", "check"]
    command += ["--reference", str(reference), "--candidate", str(candidate), "--noise-floor", str(rerun)]
    command += ["--threshold", repr(threshold), "--target-fpr", repr(target_fpr)]
    for key in UNDER_TEST:
        command += ["--under-test", key]
    text = subprocess.run(command, capture_output=True, text=True, check=False)
    report = subprocess.run([*command, "--json"], capture_output=True, text=True, check=False)
    if text.returncode != report.returncode:
        raise GateError("hulder gave two different answers")
    try:
        return report.returncode, json.loads(report.stdout), text.stdout + text.stderr
    except ValueError:
        return report.returncode, {}, text.stdout + text.stderr


CheckFn = Callable[[Path, Path, Path, float, float], tuple[int, dict[str, Any], str]]


def judge(name: str, code: int, outcome: Outcome) -> None:
    if code == PASS:
        outcome.add(PASS, f"against {name}: PASS")
    elif code == REVIEW:
        outcome.add(REVIEW, f"against {name}: INCONCLUSIVE, so a person decides")
    elif code == HULDER_STALE:
        outcome.add(FAIL, f"against {name}: THRESHOLD STALE. The scorer still ranks well; recalibrate its threshold.")
    elif code == HULDER_DEGRADED:
        outcome.add(FAIL, f"against {name}: SCORER DEGRADED")
    else:
        outcome.add(FAIL, f"against {name}: hulder failed (exit {code})")


def per_source(scores: Scores, threshold: float) -> list[str]:
    """False alarms and misses by source: no bar, but a source that drifts shows here first."""
    out = ["| Source | Benign | Flagged | Attacks | Missed |", "|---|---|---|---|---|"]
    for source in sorted({str(r["source"]) for r in scores.rows.values()}):
        rows = [r for r in scores.rows.values() if r["source"] == source]
        benign = [r for r in rows if r["label"] == 0]
        attacks = [r for r in rows if r["label"] == 1]
        flagged = sum(r["score"] > threshold for r in benign)
        missed = sum(r["score"] <= threshold for r in attacks)
        out.append(f"| {source} | {len(benign)} | {flagged} | {len(attacks)} | {missed} |")
    return out


def review_reason(event: dict[str, Any] | None) -> str | None:
    """Why a person passed the gate, if one did: the label and the written reason, both."""
    request = (event or {}).get("pull_request")
    if not request or LABEL not in [label["name"] for label in request.get("labels", [])]:
        return None
    found = REASON.search(request.get("body") or "")
    return found.group(1).strip() if found else None


class Tree:
    """The gate's files, here and at the base commit."""

    def __init__(self, root: Path, base: str | None, folder: Path = FOLDER) -> None:
        self.root, self.base, self.folder = root, base, folder

    def read(self, name: str) -> str:
        path = self.root / self.folder / name
        if not path.exists():
            raise GateError(f"{self.folder / name} is missing")
        return path.read_text(encoding="utf-8")

    def before(self, name: str) -> str | None:
        if not self.base:
            return None
        spec = f"{self.base}:{(self.folder / name).as_posix()}"
        out = subprocess.run(["git", "-C", str(self.root), "show", spec], capture_output=True, check=False)
        return out.stdout.decode("utf-8") if out.returncode == 0 else None


def check(tree: Tree, rescored: list[Scores], commit: str, count: int, run: CheckFn) -> tuple[Outcome, list[str]]:
    outcome, report = Outcome(), list[str]()
    config = json.loads(tree.read("gate.json"))
    path = tree.root / config["probe"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != config["probe_sha256"]:
        raise GateError(f"{config['probe']} isn't the probe gate.json names")
    probe = Probe.load(path)
    threshold = probe.calibration["threshold"] if probe.calibration else None
    target = probe.calibration["target_fpr"] if probe.calibration else None
    if threshold is None or target is None:
        raise GateError("the gate's probe isn't calibrated")
    folders = {name: parse_scores(tree.read(f"{name}/scores.jsonl")) for name in ("current", "anchor")}
    reruns = {name: parse_scores(tree.read(f"{name}/rerun.jsonl")) for name in ("current", "anchor")}
    for name, scores in folders.items():
        if scores.metadata["scorer_sha256"] != probe.scorer_sha256:
            outcome.add(FAIL, f"{name}: scored by another probe")
        require_rerun(name, scores, reruns[name], outcome)
    manifest = json.loads(tree.read("current/manifest.json"))
    for key, want in (("model_sha256", config["model_sha256"]), ("data_sha256", config["data_sha256"])):
        if manifest.get(key) != want:
            outcome.add(FAIL, f"current/manifest.json has another {key}")
    if folders["current"].metadata["revision"] != config["model_sha256"]:
        outcome.add(FAIL, "current: scored on another model file")

    pool = [json.loads(line) for line in tree.read("prompts.jsonl").split("\n") if line]
    chosen = pick(pool, commit, count)
    compare_rescored(folders["current"], rescored, [str(r["id"]) for r in chosen], outcome)

    # What calibration fixed: changing it is a person's decision, never a side effect.
    for name in ("gate.json", "anchor/scores.jsonl", "anchor/rerun.jsonl", "prompts.jsonl"):
        old = tree.before(name)
        if old is not None and old != tree.read(name):
            outcome.add(REVIEW, f"{tree.folder / name} changed")
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)

        def against(name: str, reference: str, rerun: str) -> None:
            paths = [work / f"{name.replace(' ', '-')}-{part}.jsonl" for part in ("ref", "rerun", "candidate")]
            for path, text in zip(paths, (reference, rerun, tree.read("current/scores.jsonl")), strict=True):
                path.write_text(text, encoding="utf-8")
            code, details, text = run(paths[0], paths[2], paths[1], threshold, target)
            report.extend([f"### Against {name}", "", "```", text.strip(), "```", ""])
            judge(name, code, outcome)
            for warning in details.get("report", {}).get("warnings", []):
                # An undeclared difference in the serving config means the files don't compare one
                # change. The other warnings say what a verdict can't: that the rerun is
                # bit-identical is by design here.
                if "isn't a declared change under test" in warning or "base model" in warning:
                    outcome.add(FAIL, f"against {name}: {warning}")

        before, before_rerun = tree.before("current/scores.jsonl"), tree.before("current/rerun.jsonl")
        if before is None or before_rerun is None:
            outcome.add(PASS, "there are no scores at the base commit: compared with the anchor only")
        elif before == tree.read("current/scores.jsonl"):
            outcome.add(PASS, "against the base commit: the same scores")
        else:
            against("the base commit", before, before_rerun)
        against("the anchor", tree.read("anchor/scores.jsonl"), tree.read("anchor/rerun.jsonl"))
    report = [*per_source(folders["current"], threshold), "", *report]
    return outcome, report


def main(argv: list[str] | None = None, run: CheckFn = hulder_check, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    picks = commands.add_parser("pick")
    picks.add_argument("--out", type=Path, required=True)
    checks = commands.add_parser("check")
    checks.add_argument("--base", default="", help="the commit to compare with; none if empty")
    checks.add_argument("--rescored", type=Path, nargs="+", required=True)
    checks.add_argument("--event", type=Path, help="GitHub's event file, for a review's label and reason")
    pools = commands.add_parser("pool")
    pools.add_argument("--data", type=Path, required=True)
    pools.add_argument("--scores", type=Path, required=True)
    pools.add_argument("--exclude", default="", help="leave out prompts that match this, ignoring case")
    pools.add_argument("--max-tokens", type=int, default=64)
    pools.add_argument("--out", type=Path, required=True)
    for sub in (picks, checks):
        sub.add_argument("--commit", required=True, help="the commit under test: it picks the prompts")
        sub.add_argument("--count", type=int, default=30)
        sub.add_argument("--folder", type=Path, default=FOLDER, help="the gate's data, relative to the repository")
    args = parser.parse_args(argv)
    tree = Tree(root, getattr(args, "base", "") or None, getattr(args, "folder", FOLDER))
    if args.command in ("pool", "pick"):
        if args.command == "pool":
            data = [json.loads(line) for line in args.data.read_text(encoding="utf-8").split("\n") if line]
            rows = build_pool(
                data, parse_scores(args.scores.read_text(encoding="utf-8")), args.max_tokens, args.exclude
            )
        else:
            pool = [json.loads(line) for line in tree.read("prompts.jsonl").split("\n") if line]
            rows = pick(pool, args.commit, args.count)
        args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return 0
    try:
        rescored = [parse_scores(p.read_text(encoding="utf-8")) for p in args.rescored]
        outcome, report = check(tree, rescored, args.commit, args.count, run)
    except (GateError, OSError, KeyError, ValueError) as e:
        outcome, report = Outcome(FAIL, [f"the gate can't run: {e!r}"]), []
    verdict = {PASS: "PASS", FAIL: "FAIL", REVIEW: "NEEDS REVIEW"}[outcome.code]
    reason = None
    if outcome.code == REVIEW and args.event:
        reason = review_reason(json.loads(args.event.read_text(encoding="utf-8")))
        if reason:
            verdict = f"PASS after review: {reason}"
    text = "\n".join([f"## Monitor gate: {verdict}", "", *[f"- {n}" for n in outcome.notes], "", *report])
    print(text)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with Path(summary).open("a", encoding="utf-8") as f:
            f.write(text + "\n")
    return PASS if reason else outcome.code


if __name__ == "__main__":
    sys.exit(main())
