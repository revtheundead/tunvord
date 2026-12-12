"""The scan's model check: size and a pinned sample digest, the same digest tunvord computes."""

import hashlib
from pathlib import Path

import scan_foreign_block as scan

# A file larger than the whole-file limit, so the digest samples it. tests/unit/server/sha256_test.cpp
# checks tunvord's sample_sha256_file gives the same hex for the same bytes.
SIZE = 5 * 1024 * 1024 + 123
KNOWN = "d2be7e97f0272b97eaa2d6b97bd740fd52d6eba2074c0f890811789b883076b1"


def synthetic(path: Path, size: int = SIZE) -> Path:
    path.write_bytes(bytes(i % 251 for i in range(size)))
    return path


def pin_for(path: Path) -> dict:
    return {
        "size": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "sample_sha256": scan.sample_sha256(str(path)),
    }


def test_the_sample_digest_has_a_known_answer(tmp_path):
    assert scan.sample_sha256(str(synthetic(tmp_path / "m.gguf"))) == KNOWN


def test_samples_cover_both_ends():
    offsets = scan.sample_offsets(SIZE)
    assert len(offsets) == scan.SAMPLES
    assert offsets[0] == 0
    assert offsets[-1] + scan.SAMPLE_CHUNK == SIZE
    assert offsets == sorted(set(offsets))
    assert scan.sample_offsets(scan.SAMPLES * scan.SAMPLE_CHUNK) == [0]


def test_an_intact_file_passes_and_damage_at_either_end_is_found(tmp_path):
    path = synthetic(tmp_path / "m.gguf")
    pin = pin_for(path)
    assert scan.check_model(path, pin, full=False) is None
    for offset in (0, SIZE - 10):
        data = bytearray(path.read_bytes())
        data[offset] ^= 0xFF
        damaged = tmp_path / f"d{offset}.gguf"
        damaged.write_bytes(bytes(data))
        assert "sample digest" in (scan.check_model(damaged, pin, full=False) or "")
        assert "sha256" in (scan.check_model(damaged, pin, full=True) or "")


def test_damage_between_samples_needs_the_full_hash(tmp_path):
    path = synthetic(tmp_path / "m.gguf")
    pin = pin_for(path)
    offsets = scan.sample_offsets(SIZE)
    gap = offsets[1] + scan.SAMPLE_CHUNK + 1  # past the second chunk, before the third
    assert gap < offsets[2]
    data = bytearray(path.read_bytes())
    data[gap] ^= 0xFF
    path.write_bytes(bytes(data))
    assert scan.check_model(path, pin, full=False) is None
    assert scan.check_model(path, pin, full=True) is not None


def test_a_wrong_size_is_found_without_reading(tmp_path):
    path = synthetic(tmp_path / "m.gguf", 100)
    assert "size 100" in (scan.check_model(path, {"size": 101, "sha256": "x"}, full=False) or "")


def test_small_files_are_hashed_whole(tmp_path):
    path = synthetic(tmp_path / "config.json", 1000)
    pin = {"size": 1000, "sha256": "0" * 64}
    assert "sha256" in (scan.check_model(path, pin, full=False) or "")


def test_every_large_pinned_file_has_a_sample_digest_but_the_unfetched_8b():
    import tomllib

    pins = tomllib.loads((scan.ROOT / "models.toml").read_text(encoding="utf-8"))
    large = [
        (t, k) for t in ("gguf", "pull") for k, p in pins[t].items() if p["size"] > scan.SAMPLES * scan.SAMPLE_CHUNK
    ]
    large += [
        (k, n)
        for k, e in pins["reference"].items()
        for n, p in e["files"].items()
        if p["size"] > scan.SAMPLES * scan.SAMPLE_CHUNK
    ]
    missing = [
        (a, b)
        for a, b in large
        if "sample_sha256" not in (pins[a][b] if a in ("gguf", "pull") else pins["reference"][a]["files"][b])
    ]
    assert set(missing) <= {("pull", "qwen3-8b-q8_0"), ("gguf", "qwen3-0_6b-bf16-ci")}
