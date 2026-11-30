"""The reference harness's light helpers, and an opt-in end-to-end run."""

import json
import os
from pathlib import Path

import pytest

from tunvord.reference import PinnedFile, check_file, load_model, load_prompts, prompts_sha256, sha256_file

ROOT = Path(__file__).resolve().parents[2]


def test_the_pinned_reference_model_names_a_revision_and_hashes_every_file():
    model = load_model(ROOT / "models.toml", "qwen3-0_6b")
    assert model.repo == "Qwen/Qwen3-0.6B"
    assert len(model.revision) == 40
    names = {f.name for f in model.files}
    assert {"model.safetensors", "tokenizer.json", "config.json"} <= names
    assert all(len(f.sha256) == 64 and f.size > 0 for f in model.files)


def test_an_unknown_model_names_the_known_ones():
    with pytest.raises(SystemExit, match="qwen3-0_6b"):
        load_model(ROOT / "models.toml", "missing")


def test_check_file_accepts_a_match_and_names_what_differs(tmp_path):
    path = tmp_path / "f.bin"
    path.write_bytes(b"tunvord")
    good = PinnedFile("f.bin", 7, sha256_file(path))
    check_file(path, good)
    with pytest.raises(SystemExit, match="size"):
        check_file(path, PinnedFile("f.bin", 8, good.sha256))
    with pytest.raises(SystemExit, match="sha256"):
        check_file(path, PinnedFile("f.bin", 7, "0" * 64))


def test_the_prompts_load_and_hash_stably():
    prompts = load_prompts()
    assert len(prompts) >= 3
    assert prompts_sha256(prompts) == prompts_sha256(list(prompts))


@pytest.mark.reference
@pytest.mark.skipif(not os.environ.get("TUNVORD_RUN_REFERENCE"), reason="set TUNVORD_RUN_REFERENCE=1")
def test_the_harness_writes_tokens_logits_and_a_manifest(tmp_path):
    pytest.importorskip("torch")
    from safetensors.numpy import load_file

    from tunvord.reference.__main__ import run

    out = run(ROOT / "models.toml", "qwen3-0_6b", tmp_path / "ref", ROOT / ".cache" / "hf", threads=4)
    manifest = json.loads((out / "manifest.json").read_text())
    tensors = load_file(str(out / "reference.safetensors"))
    assert manifest["prompts"] == len(load_prompts())
    assert manifest["output_sha256"] == sha256_file(out / "reference.safetensors")
    for i in range(manifest["prompts"]):
        tokens, logits = tensors[f"tokens.{i}"], tensors[f"logits.{i}"]
        assert logits.shape == (tokens.shape[0], 151936)
        assert logits.dtype.name == "float32"
