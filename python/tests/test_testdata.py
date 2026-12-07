"""The committed test fixtures are exactly what the generator writes, and the tiny model's
reference matches its manifest."""

import json
from pathlib import Path

import numpy as np
import pytest

from tunvord.reference import sha256_file
from tunvord.testdata import FILES, TINY, round_to_bf16, tiny_vocab, tiny_weights, write_all

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


def test_the_committed_fixtures_match_a_fresh_generation(tmp_path):
    for path in write_all(tmp_path):
        committed = FIXTURES / path.name
        assert committed.read_bytes() == path.read_bytes(), (
            f"{committed} differs from the generator: run python -m tunvord.testdata"
        )


def test_every_fixture_is_listed():
    assert {p.name for p in FIXTURES.glob("*.gguf")} == {
        *FILES,
        "tiny-qwen3-reference.gguf",
        "tokenizer-tiny-cases.gguf",
        "tokenizer-qwen3-cases.gguf",
        "template-cases.gguf",
        "pr-slice-tiny.gguf",
        "pr-slice-qwen3-0_6b.gguf",
        "qwen3-0_6b-happy.cvec.gguf",  # made by llama.cpp's cvec-generator (cvec-prompts/README.md)
    }


def test_the_tiny_weights_are_exact_in_bf16():
    for name, value in tiny_weights().items():
        assert np.array_equal(round_to_bf16(value), value), name


def test_bf16_rounding_ties_to_even():
    # 1 + 2^-8 is halfway between two bfloat16 values; even rounds down, odd rounds up.
    halfway_even = np.array([1.0 + 2.0**-8], dtype=np.float32)
    halfway_odd = np.array([1.0 + 3 * 2.0**-8], dtype=np.float32)
    assert round_to_bf16(halfway_even)[0] == 1.0
    assert round_to_bf16(halfway_odd)[0] == 1.0 + 4 * 2.0**-8


def test_the_tiny_vocabulary_is_unique_and_full():
    tokens, types, merges = tiny_vocab()
    assert len(tokens) == TINY.vocab_size == len(set(tokens)) == len(types)
    assert len(merges) == TINY.vocab_size - 256 - 7
    for merge in merges:
        a, b = merge.split(" ")
        assert a + b in tokens


@pytest.mark.parametrize("name", ["tiny-qwen3-reference.gguf"])
def test_the_tiny_reference_matches_its_manifest(name):
    manifest = json.loads((FIXTURES / "tiny-qwen3-reference.json").read_text())
    assert manifest["output_sha256"] == sha256_file(FIXTURES / name)


@pytest.mark.parametrize("name", ["tokenizer-tiny-cases.gguf", "tokenizer-qwen3-cases.gguf"])
def test_the_tokenizer_cases_hold_the_current_corpus(name):
    import gguf

    from tunvord.reference.tokenizer_cases import corpus

    field = gguf.GGUFReader(str(FIXTURES / name)).fields["cases.text"]
    texts = [bytes(field.parts[i]).decode("utf-8") for i in field.data]
    assert texts == corpus(), f"{name} is stale: run python -m tunvord.reference.tokenizer_cases"


def test_the_template_cases_hold_the_current_corpus():
    import gguf

    from tunvord.reference.template_cases import corpus

    field = gguf.GGUFReader(str(FIXTURES / "template-cases.gguf")).fields["cases.input"]
    inputs = [json.loads(bytes(field.parts[i]).decode("utf-8")) for i in field.data]
    want = [{k: v for k, v in case.items() if k != "benign"} for case in corpus()]
    assert inputs == want, "template-cases.gguf is stale: run python -m tunvord.reference.template_cases"


def test_the_tiny_pr_slice_is_current(tmp_path):
    from tunvord.reference.pr_slice import run_tiny

    fresh = run_tiny(FIXTURES, tmp_path / "pr-slice-tiny.gguf")
    assert fresh.read_bytes() == (FIXTURES / "pr-slice-tiny.gguf").read_bytes()
