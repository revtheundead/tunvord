import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from tunvord.correctness import write_token_file
from tunvord.gate import output

VOCAB, LAYERS, HIDDEN, N = 5, 2, 3, 128


def write_run(path: Path, logits: list[npt.NDArray[np.float32]]) -> None:
    """teacher_forced's layout: per window, logits then residuals."""
    with path.open("wb") as f:
        for window in logits:
            window.astype("<f4").tofile(f)
            np.zeros((LAYERS, len(window), HIDDEN), dtype="<f4").tofile(f)


def test_identical_logits_have_no_divergence() -> None:
    x = np.random.default_rng(0).normal(size=(N, VOCAB)).astype(np.float32)
    w = output.compare_window(x, x)
    assert np.allclose(w.kl, 0.0)
    assert w.agree.all()


def test_kl_matches_a_hand_computed_value() -> None:
    p = np.log(np.array([[0.5, 0.5]], dtype=np.float32))
    q = np.log(np.array([[0.9, 0.1]], dtype=np.float32))
    w = output.compare_window(p, q)
    assert w.kl[0] == pytest.approx(0.5 * np.log(0.5 / 0.9) + 0.5 * np.log(0.5 / 0.1), rel=1e-6)


def test_logits_are_read_past_the_residuals(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    windows = [rng.normal(size=(n, VOCAB)).astype(np.float32) for n in (4, 7)]
    write_run(tmp_path / "r.bin", windows)
    read = list(output.read_logits(tmp_path / "r.bin", [4, 7], VOCAB, LAYERS, HIDDEN))
    assert all(np.array_equal(a, b) for a, b in zip(read, windows, strict=True))
    with pytest.raises(ValueError, match="longer"):
        list(output.read_logits(tmp_path / "r.bin", [4], VOCAB, LAYERS, HIDDEN))
    with pytest.raises(ValueError, match="early"):
        list(output.read_logits(tmp_path / "r.bin", [4, 7, 2], VOCAB, LAYERS, HIDDEN))


def test_bounds_bracket_the_mean() -> None:
    rng = np.random.default_rng(2)
    per_window = [output.Window(rng.random(N) * 1e-3, rng.random(N) < 0.99) for _ in range(40)]
    s = output.summarise(per_window, output.FIRST, output.LAST, np.random.default_rng(3))
    assert s.positions == 40 * (output.LAST - output.FIRST)
    assert s.kl_upper > s.mean_kl
    assert s.top1_lower < s.top1


def run_gate(tmp_path: Path, noise: float, llama_kl: float) -> tuple[int, dict[str, Any]]:
    rng = np.random.default_rng(4)
    write_token_file(tmp_path / "part-0.gguf", [np.arange(N, dtype=np.int64)] * 3)
    ref = [rng.normal(size=(N, VOCAB)).astype(np.float32) for _ in range(3)]
    write_run(tmp_path / "ref.bin", ref)
    write_run(tmp_path / "cand.bin", [r + rng.normal(scale=noise, size=r.shape).astype(np.float32) for r in ref])
    argv = ["compare", "--tokens", str(tmp_path), "--reference", str(tmp_path / "ref.bin")]
    argv += ["--candidate", str(tmp_path / "cand.bin"), "--vocab", str(VOCAB), "--layers", str(LAYERS)]
    argv += ["--hidden", str(HIDDEN), "--llama-kl", str(llama_kl), "--out", str(tmp_path / "out.json")]
    code = output.main(argv)
    result: dict[str, Any] = json.loads((tmp_path / "out.json").read_text())
    return code, result


def test_a_small_change_passes_and_a_large_one_fails(tmp_path: Path) -> None:
    code, result = run_gate(tmp_path, 1e-3, 1e-2)
    assert code == 0 and result["verdict"].startswith("PASS")
    code, result = run_gate(tmp_path, 1.0, 1e-2)
    assert code == 1 and result["verdict"].startswith("FAIL")
    assert result["windows"] == 3
