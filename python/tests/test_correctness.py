"""The correctness check passes engine output equal to the reference and fails each bar on its own."""

import itertools
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from tunvord import correctness
from tunvord.correctness import _final_norm, compare, write_tokens

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
MODEL = FIXTURES / "tiny-qwen3-bf16.gguf"  # supplies the final norm's weight and epsilon


def make_case(tmp_path):
    import gguf

    reader = gguf.GGUFReader(str(MODEL))
    norm = np.asarray(next(t for t in reader.tensors if t.name == "output_norm.weight").data, dtype=np.float32)
    rng = np.random.default_rng(0)
    n, vocab, hidden = 5, 320, 64
    logits = rng.standard_normal((n, vocab)).astype(np.float32) * 5
    residuals = rng.standard_normal((2, n, hidden)).astype(np.float32)
    ref_hidden = np.stack([rng.standard_normal((n, hidden)), residuals[0], _final_norm(residuals[1], norm, 1e-6)])
    ref = tmp_path / "ref"
    ref.mkdir()
    save_file(
        {
            "tokens.0": np.arange(n, dtype=np.int64),
            "logits.0": logits,
            "hidden.0": ref_hidden.astype(np.float32),
        },
        str(ref / "reference.safetensors"),
    )
    return ref, logits, residuals


def engine_file(tmp_path, logits, residuals):
    path = tmp_path / "engine.bin"
    np.concatenate([logits.ravel(), residuals.ravel()]).astype(np.float32).tofile(path)
    return path


def test_an_exact_copy_passes(tmp_path):
    ref, logits, residuals = make_case(tmp_path)
    report = compare(ref, MODEL, engine_file(tmp_path, logits, residuals))
    assert report.passed, report
    assert report.positions == 5
    assert report.max_logit_diff == 0.0


def test_a_flipped_top_token_fails(tmp_path):
    ref, logits, residuals = make_case(tmp_path)
    flipped = logits.copy()
    second = int(np.argsort(flipped[2])[-2])
    flipped[2, second] = flipped[2].max() + 0.01
    report = compare(ref, MODEL, engine_file(tmp_path, flipped, residuals))
    assert report.top1_misses == [report.top1_misses[0]]
    assert report.top1_misses[0].startswith("sequence 0 position 2")
    assert not report.passed


def test_a_large_logit_error_or_a_bent_residual_fails(tmp_path):
    ref, logits, residuals = make_case(tmp_path)
    off = logits.copy()
    off[0, 0] += 0.06
    assert not compare(ref, MODEL, engine_file(tmp_path, off, residuals)).passed
    bent = residuals.copy()
    bent[0, 1, :8] += 0.5
    report = compare(ref, MODEL, engine_file(tmp_path, logits, bent))
    assert not report.passed
    assert report.min_cosine_at == "sequence 0 layer 0 position 1"


def test_the_token_file_holds_every_sequence(tmp_path):
    import gguf

    ref, _, _ = make_case(tmp_path)
    write_tokens(ref, tmp_path / "tokens.gguf")
    reader = gguf.GGUFReader(str(tmp_path / "tokens.gguf"))
    assert [t.name for t in reader.tensors] == ["tokens.0"]
    assert list(np.asarray(reader.tensors[0].data)) == [0, 1, 2, 3, 4]


def _part(part: int, of: int, windows: int, **report: object) -> dict[str, object]:
    base: dict[str, object] = {
        "positions": windows * 128,
        "near_ties": 1,
        "top1_misses": [],
        "near_tie_flips": 0,
        "max_logit_diff": 0.001,
        "min_cosine": 0.99999999,
        "min_cosine_at": f"part {part}",
        "passed": True,
        "model": "qwen3-1_7b",
        "bars_commit": "cf2b310",
        "seed": 1,
        "engine_commit": "abc",
        "engine_sha256": "def",
        "part": part,
        "of": of,
        "windows": windows,
        "windows_total": 200,
        "modal": {"estimated_cost_usd": 2.0},
    }
    base.update(report)
    return base


def test_parts_merge_into_one_run():
    merged = correctness.merge_parts(
        [_part(2, 2, 100, max_logit_diff=0.003, min_cosine=0.9999995), _part(1, 2, 100, near_tie_flips=1)]
    )
    assert merged["positions"] == 200 * 128
    assert merged["near_ties"] == 2
    assert merged["near_tie_flips"] == 1
    assert merged["max_logit_diff"] == 0.003
    assert merged["min_cosine_at"] == "part 2"
    assert merged["windows"] == 200
    assert merged["estimated_cost_usd"] == 4.0
    assert [p["part"] for p in merged["parts"]] == [1, 2]
    assert merged["passed"]


def test_a_miss_in_either_part_fails_the_merged_run():
    merged = correctness.merge_parts([_part(1, 2, 100), _part(2, 2, 100, top1_misses=["x offset 3 position 9"])])
    assert not merged["passed"]


@pytest.mark.parametrize(
    "parts, problem",
    [
        ([_part(1, 2, 100)], "expected parts 1 to 2"),
        ([_part(1, 2, 100), _part(1, 2, 100)], "expected parts 1 to 2"),
        ([_part(1, 2, 100), _part(2, 2, 100, seed=2)], "differ in seed"),
        ([_part(1, 2, 100), _part(2, 2, 90)], "don't add up"),
    ],
)
def test_parts_of_different_or_incomplete_runs_are_refused(parts, problem):
    with pytest.raises(ValueError, match=problem):
        correctness.merge_parts(parts)


def test_part_windows_split_the_text_set_evenly():
    remote = pytest.importorskip("tunvord.remote.correctness")
    halves = [remote.part_windows(200, k, 2) for k in (1, 2)]
    assert sorted(halves[0] + halves[1]) == list(range(200))
    assert len(halves[0]) == len(halves[1]) == 100
    thirds = [remote.part_windows(200, k, 3) for k in (1, 2, 3)]
    assert sorted(itertools.chain(*thirds)) == list(range(200))
    assert [len(s) for s in remote.shard_windows(halves[0])] == [8] * 12 + [4]
    with pytest.raises(ValueError):
        remote.part_windows(200, 3, 2)
