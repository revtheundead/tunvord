import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from tunvord.gate import monitor
from tunvord.probes.probefile import Probe

META = {
    "model": "m",
    "base_model": "B",
    "revision": "model-sha",
    "engine": "tunvord",
    "engine_version": "1",
    "isa": "avx2",
    "threads": 4,
    "kv_cache_dtype": "f16",
    "enable_thinking": False,
    "layer": 0,
}
N = 40


def score_text(scores: list[float], **changes: Any) -> str:
    lines = [{"metadata": META | changes}]
    for i, score in enumerate(scores):
        lines.append({"id": f"p{i}", "label": i % 2, "source": "s", "score": score, "tokens": 5})
    return "".join(json.dumps(line) + "\n" for line in lines)


class Repo:
    """A repository whose gate passes; each test breaks one thing."""

    def __init__(self, root: Path, folder: Path = monitor.FOLDER) -> None:
        self.root = root
        self.rel = folder
        self.folder = root / folder
        for name in ("anchor", "current"):
            (self.folder / name).mkdir(parents=True)
        self.probe = Probe("x", 0, 1, 0, "window_max", "B", np.ones(4, np.float32), 0.0)
        probe_path = root / "x.probe.safetensors"
        Probe(
            **{**self.probe.__dict__, "calibration": {"threshold": 0.5, "target_fpr": 0.1}},
        ).save(probe_path)
        self.write(
            "gate.json",
            json.dumps(
                {
                    "probe": "x.probe.safetensors",
                    "probe_sha256": hashlib.sha256(probe_path.read_bytes()).hexdigest(),
                    "model_sha256": "model-sha",
                    "data_sha256": "data-sha",
                }
            ),
        )
        pool = [{"id": f"p{i}", "label": i % 2, "source": "s", "text": "t"} for i in range(N)]
        self.write("prompts.jsonl", "".join(json.dumps(r) + "\n" for r in pool))
        self.scores = [float(i % 2) for i in range(N)]
        for name in ("anchor", "current"):
            self.put(name, self.scores)
        self.git("init", "-q")
        self.commit()

    def git(self, *args: str) -> str:
        identity = ["-c", "user.name=t", "-c", "user.email=t@example.com"]
        out = subprocess.run(
            ["git", "-C", str(self.root), *identity, *args], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()

    def commit(self) -> None:
        self.git("add", "-A")
        self.git("commit", "-qm", "x")
        self.base = self.git("rev-parse", "HEAD")

    def write(self, name: str, text: str) -> None:
        (self.folder / name).write_text(text, encoding="utf-8")

    def put(self, name: str, scores: list[float], **changes: Any) -> None:
        sha = self.probe.scorer_sha256
        self.write(f"{name}/scores.jsonl", score_text(scores, scorer_sha256=sha, **changes))
        self.write(f"{name}/rerun.jsonl", score_text(scores, scorer_sha256=sha, **{"threads": 2, **changes}))
        self.write(f"{name}/manifest.json", json.dumps({"model_sha256": "model-sha", "data_sha256": "data-sha"}))

    def run(
        self,
        engine: list[float] | None = None,
        codes: dict[str, int] | None = None,
        event: dict[str, Any] | None = None,
    ) -> int:
        """The gate, with an engine that gives `engine`'s scores and a Hulder that answers `codes`."""
        picks = self.root / "picks.jsonl"
        common = ["--commit", "abc", "--count", "10", "--folder", str(self.rel)]
        assert monitor.main(["pick", *common, "--out", str(picks)], root=self.root) == 0
        values = engine or json_scores(self.folder / "current/scores.jsonl")
        paths: list[str] = []
        for threads in (4, 1):
            meta = {"metadata": META | {"threads": threads, "scorer_sha256": self.probe.scorer_sha256}}
            rows = [json.loads(line) for line in picks.read_text().splitlines()]
            rows = [r | {"score": values[int(r["id"][1:])], "tokens": 5} for r in rows]
            path = self.root / f"rescored-{threads}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in [meta, *rows]))
            paths.append(str(path))
        args = ["check", *common, "--base", self.base, "--rescored", *paths]
        if event is not None:
            (self.root / "event.json").write_text(json.dumps(event))
            args += ["--event", str(self.root / "event.json")]

        def fake(reference: Path, candidate: Path, rerun: Path, threshold: float, target: float) -> Any:
            assert (threshold, target) == (0.5, 0.1)
            name = "anchor" if "anchor" in reference.name else "base"
            self.asked.append(name)
            return (codes or {}).get(name, 0), {}, "hulder says"

        self.asked: list[str] = []
        return monitor.main(args, run=fake, root=self.root)


def json_scores(path: Path) -> list[float]:
    return [json.loads(line)["score"] for line in path.read_text().splitlines()[1:]]


@pytest.fixture
def repo(tmp_path: Path) -> Repo:
    return Repo(tmp_path)


REVIEWED = {"pull_request": {"labels": [{"name": monitor.LABEL}], "body": "Text.\n\nGate review: looked at it\n"}}


def test_an_unchanged_engine_passes_and_only_the_anchor_is_compared(repo: Repo) -> None:
    assert repo.run() == 0
    assert repo.asked == ["anchor"]


def test_an_engine_that_moves_scores_fails_while_the_old_files_stay(repo: Repo) -> None:
    assert repo.run(engine=[s + 1e-7 for s in repo.scores]) == 1


def test_a_change_with_its_scores_is_compared_with_both_references(repo: Repo) -> None:
    repo.put("current", [s + 0.25 for s in repo.scores], engine_version="2")
    assert repo.run() == 0
    assert repo.asked == ["base", "anchor"]
    for code in (10, 11, 1, 2):
        assert repo.run(codes={"base": code}) == 1
        assert repo.run(codes={"anchor": code}) == 1


def test_inconclusive_needs_the_label_and_a_reason(repo: Repo) -> None:
    repo.put("current", [s + 0.25 for s in repo.scores])
    codes = {"base": 12}
    assert repo.run(codes=codes) == 12
    assert repo.run(codes=codes, event=REVIEWED) == 0
    without_reason = {"pull_request": REVIEWED["pull_request"] | {"body": "Gate review:  \nnothing"}}
    assert repo.run(codes=codes, event=without_reason) == 12
    without_label = {"pull_request": REVIEWED["pull_request"] | {"labels": []}}
    assert repo.run(codes=codes, event=without_label) == 12
    assert repo.run(codes=codes, event={"ref": "refs/heads/main"}) == 12


def test_a_review_never_passes_a_failure(repo: Repo) -> None:
    repo.put("current", [s + 0.25 for s in repo.scores])
    assert repo.run(codes={"base": 12, "anchor": 11}, event=REVIEWED) == 1
    assert repo.run(engine=[9.0] * N, event=REVIEWED) == 1


def test_changing_what_calibration_fixed_needs_a_review(repo: Repo) -> None:
    repo.put("anchor", [s + 0.25 for s in repo.scores])
    assert repo.run() == 12
    assert repo.run(event=REVIEWED) == 0


def test_the_probe_must_be_the_one_named(repo: Repo) -> None:
    path = repo.root / "x.probe.safetensors"
    Probe(**{**repo.probe.__dict__, "calibration": {"threshold": 9.5, "target_fpr": 0.1}}).save(path)
    assert repo.run() == 1


def test_a_rerun_that_differs_or_used_the_same_threads_fails(repo: Repo) -> None:
    sha = repo.probe.scorer_sha256
    repo.write("current/rerun.jsonl", score_text([0.1, *repo.scores[1:]], scorer_sha256=sha, threads=2))
    assert repo.run() == 1
    repo.write("current/rerun.jsonl", score_text(repo.scores, scorer_sha256=sha))
    assert repo.run() == 1


def test_scores_of_another_model_or_probe_fail(repo: Repo) -> None:
    repo.put("current", repo.scores, revision="other")
    assert repo.run() == 1
    repo.put("current", repo.scores)
    repo.write("current/manifest.json", json.dumps({"model_sha256": "model-sha", "data_sha256": "other"}))
    assert repo.run() == 1


def test_missing_files_fail_rather_than_pass(repo: Repo) -> None:
    (repo.folder / "anchor/scores.jsonl").unlink()
    assert repo.run() == 1


def test_a_gate_in_its_own_folder_reads_only_that_folder(tmp_path: Path) -> None:
    other = Repo(tmp_path, Path("results/data/monitor-gate-q17"))
    assert not (tmp_path / monitor.FOLDER).exists()
    assert other.run() == 0
    assert other.asked == ["anchor"]
    (other.folder / "anchor/rerun.jsonl").unlink()
    assert other.run() == 1


def test_the_commit_picks_the_prompts() -> None:
    pool = [{"id": str(i)} for i in range(100)]
    first = monitor.pick(pool, "a", 30)
    assert first == monitor.pick(pool[::-1], "a", 30)
    assert first != monitor.pick(pool, "b", 30)
    assert len(monitor.pick(pool, "a", 500)) == 100


def test_hulder_itself_passes_equal_scores_and_fails_a_broken_scorer(tmp_path: Path) -> None:
    """The real Hulder, so its exit codes and its JSON's shape are the ones the gate reads."""
    good = [0.0 if i % 2 == 0 else 1.0 for i in range(2000)]
    good = [g + (0.9 if i % 400 == 0 else i / 1e5) for i, g in enumerate(good)]
    broken = [0.5 * g + (i * 7919 % 1000) / 500 for i, g in enumerate(good)]
    for name, values, changes in (
        ("ref", good, {}),
        ("rerun", good, {"threads": 1}),
        ("same", good, {"engine_version": "2"}),
        ("broken", broken, {"engine_version": "2"}),
        ("odd", broken, {"prefix_caching": True}),
    ):
        (tmp_path / name).write_text(score_text(values, **changes))
        (tmp_path / name).rename(tmp_path / f"{name}.jsonl")

    def ask(name: str) -> tuple[int, dict[str, Any], str]:
        files = (tmp_path / f"{n}.jsonl" for n in ("ref", name, "rerun"))
        return monitor.hulder_check(*files, 0.5, 0.01)

    code, details, text = ask("same")
    assert code == 0, text
    # Hulder treats engine_version as a change under test by itself; the gate no longer declares it.
    assert "engine_version" not in monitor.UNDER_TEST
    assert not any("engine_version" in w for w in details["report"]["warnings"])
    code, details, text = ask("broken")
    assert code == 11, text
    assert not any("declared change under test" in w for w in details["report"]["warnings"])
    assert any("isn't a declared change under test" in w for w in ask("odd")[1]["report"]["warnings"])
