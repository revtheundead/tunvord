"""The correctness check passes engine output equal to the reference and fails each bar on its own."""

from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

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
