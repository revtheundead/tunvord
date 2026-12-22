""".github/scripts/changes.py decides which CI jobs a change needs."""

import changes
import pytest

ALL = {"code": True, "tsan": True, "slice": True, "gate": True, "fuzz": True}
NONE = dict.fromkeys(ALL, False)


@pytest.mark.parametrize(
    ("paths", "want"),
    [
        (["docs/a.md", "README.md", "results/README.md"], NONE),
        ([], NONE),
        (["scripts/toolchain.py"], NONE | {"code": True}),
        (["python/src/tunvord/reference/convert.py"], NONE | {"code": True, "slice": True}),
        (["src/kernels/rows.cpp"], NONE | {"code": True, "slice": True, "gate": True}),
        (["docs/a.md", "src/chat/lexer.cpp"], NONE | {"code": True, "gate": True, "fuzz": True}),
        (["results/data/monitor-gate/current/scores.jsonl"], NONE | {"code": True, "gate": True}),
        (["results/data/monitor-gate-q17/anchor/rerun.jsonl"], NONE | {"code": True, "gate": True}),
        (["src/server/server.cpp"], NONE | {"code": True, "tsan": True, "fuzz": True}),
        (["src/intervene/intervene.cpp"], NONE | {"code": True, "tsan": True, "fuzz": True}),
        (["src/model/model.cpp"], NONE | {"code": True, "tsan": True, "slice": True, "gate": True}),
        (["results/data/run.json"], NONE | {"code": True}),
        (["cmake/deps.cmake"], ALL),
        ([".github/workflows/ci.yml"], ALL),
        ([".github/scripts/changes.py"], ALL),
        (None, ALL),
    ],
)
def test_paths_choose_the_jobs(paths, want):
    assert changes.needed(paths) == want


def test_a_pull_request_always_runs_the_slice():
    assert changes.needed(["docs/x.md"], pull_request=True) == {
        "code": False,
        "tsan": False,
        "slice": True,
        "gate": False,
        "fuzz": False,
    }


def test_an_unknown_base_runs_everything():
    assert changes.changed_paths("", "HEAD") is None
    assert changes.changed_paths("0" * 40, "HEAD") is None
