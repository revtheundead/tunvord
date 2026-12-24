""".github/scripts/changes.py decides which CI jobs a change needs."""

import changes
import pytest

ALL = {"code": True, "heavy": True, "tsan": True, "slice": True, "gate": True, "fuzz": True}
NONE = dict.fromkeys(ALL, False)
CODE = NONE | {"code": True, "heavy": True}


@pytest.mark.parametrize(
    ("paths", "want"),
    [
        (["docs/a.md", "README.md", "results/README.md"], NONE),
        ([], NONE),
        (["scripts/toolchain.py"], CODE),
        (["python/src/tunvord/reference/convert.py"], CODE | {"slice": True}),
        (["src/kernels/rows.cpp"], CODE | {"slice": True, "gate": True}),
        (["docs/a.md", "src/chat/lexer.cpp"], CODE | {"gate": True, "fuzz": True}),
        (["data/monitor-gate/current/scores.jsonl"], CODE | {"gate": True}),
        (["data/monitor-gate-q17/anchor/rerun.jsonl"], CODE | {"gate": True}),
        (["src/server/server.cpp"], CODE | {"tsan": True, "fuzz": True}),
        (["src/intervene/intervene.cpp"], CODE | {"tsan": True, "fuzz": True}),
        (["src/model/model.cpp"], CODE | {"tsan": True, "slice": True, "gate": True}),
        (["data/known-gaps/scores.jsonl"], CODE),
        (["data/probes/qwen3-0_6b/prompt-attack-calibrated.probe.safetensors"], CODE | {"gate": True}),
        (["cmake/deps.cmake"], ALL),
        ([".github/workflows/ci.yml"], ALL),
        ([".github/scripts/changes.py"], ALL),
        (None, ALL),
    ],
)
def test_paths_choose_the_jobs(paths, want):
    assert changes.needed(paths) == want


def test_a_pull_request_always_runs_the_slice():
    assert changes.needed(["docs/x.md"], pull_request=True) == NONE | {"slice": True}


@pytest.mark.parametrize("paths", [None, ["src/model/model.cpp"]])
def test_a_light_repository_runs_only_the_viewer_and_the_gcc_build(paths):
    assert changes.needed(paths, pull_request=True, light=True) == NONE | {"code": True}


def test_a_draft_runs_only_lint():
    assert changes.needed(None, pull_request=True, draft=True) == NONE


def test_an_unknown_base_runs_everything():
    assert changes.changed_paths("", "HEAD") is None
    assert changes.changed_paths("0" * 40, "HEAD") is None
