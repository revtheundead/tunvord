"""scripts/toolchain.py unpacks only the kept paths, symlinks included, with the top folder stripped."""

import io
import json
import tarfile
import zipfile

import toolchain


def make_archive(path):
    with tarfile.open(path, "w:xz") as t:

        def add(name, data=b"x", link=None):
            info = tarfile.TarInfo(f"LLVM-1.0-Linux/{name}")
            if link is not None:
                info.type, info.linkname = tarfile.SYMTYPE, link
                t.addfile(info)
            else:
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))

        add("bin/clang-22")
        add("bin/clang", link="clang-22")
        add("bin/opt")
        add("lib/clang/22/include/stddef.h")
        add("lib/libLLVM.so")


def test_only_kept_paths_are_unpacked(tmp_path):
    archive = tmp_path / "llvm.tar.xz"
    make_archive(archive)
    dest = tmp_path / "out" / "llvm"
    dest.parent.mkdir()
    toolchain.unpack(archive, dest, strip=1, keep=["bin/clang", "bin/clang-22", "lib/clang/"])
    files = [p for p in dest.rglob("*") if p.is_file() or p.is_symlink()]
    found = sorted(str(p.relative_to(dest)) for p in files if p.name != toolchain.MANIFEST)
    assert found == ["bin/clang", "bin/clang-22", "lib/clang/22/include/stddef.h"]
    assert (dest / "bin" / "clang").is_symlink()
    assert (dest / "bin" / "clang").read_bytes() == b"x"


def test_without_a_keep_list_everything_is_unpacked(tmp_path):
    archive = tmp_path / "llvm.tar.xz"
    make_archive(archive)
    dest = tmp_path / "out" / "llvm"
    dest.parent.mkdir()
    toolchain.unpack(archive, dest, strip=1)
    assert (dest / "bin" / "opt").is_file()
    assert (dest / "lib" / "libLLVM.so").is_file()


def test_cache_key_follows_only_its_own_pin(tmp_path, monkeypatch):
    pins = {"tools": {"llvm": {"version": "1", "keep": ["bin/clang"]}, "cmake": {"version": "1"}}}
    path = tmp_path / "toolchain.json"
    monkeypatch.setattr(toolchain, "PINS", path)

    def key_after(change):
        change(pins)
        path.write_text(json.dumps(pins))
        return toolchain.cache_key("llvm")

    first = key_after(lambda p: None)
    assert key_after(lambda p: p["tools"]["cmake"].update(version="2")) == first
    assert key_after(lambda p: p["tools"]["llvm"]["keep"].append("bin/lld")) != first


def unpacked(tmp_path):
    archive = tmp_path / "llvm.tar.xz"
    make_archive(archive)
    dest = tmp_path / "out" / "llvm"
    dest.parent.mkdir()
    toolchain.unpack(archive, dest, strip=1)
    return dest


def test_an_untouched_tree_matches_its_manifest(tmp_path):
    dest = unpacked(tmp_path)
    cached = dest / "lib" / "__pycache__" / "a.pyc"
    cached.parent.mkdir()
    cached.write_bytes(b"x")
    assert toolchain.check_unpacked(dest) == []


def test_same_size_damage_a_missing_file_and_an_extra_file_are_found(tmp_path):
    dest = unpacked(tmp_path)
    (dest / "bin" / "opt").write_bytes(b"y")
    (dest / "lib" / "libLLVM.so").unlink()
    (dest / "extra").write_bytes(b"x")
    (dest / "bin" / "clang").unlink()
    (dest / "bin" / "clang").symlink_to("opt")
    assert sorted(toolchain.check_unpacked(dest)) == [
        "changed link: bin/clang",
        "changed: bin/opt",
        "missing: lib/libLLVM.so",
        "not from the archive: extra",
    ]


def test_a_missing_or_damaged_manifest_is_a_mismatch(tmp_path):
    dest = unpacked(tmp_path)
    (dest / toolchain.MANIFEST).write_bytes(b"\x24\x1a")
    assert len(toolchain.check_unpacked(dest)) == 1
    (dest / toolchain.MANIFEST).unlink()
    assert len(toolchain.check_unpacked(dest)) == 1


def test_a_zip_gets_a_manifest_too(tmp_path):
    archive = tmp_path / "tool.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("tool", b"x")
    dest = tmp_path / "out" / "tool"
    dest.parent.mkdir()
    toolchain.unpack(archive, dest, strip=0)
    assert toolchain.check_unpacked(dest) == []
    (dest / "tool").write_bytes(b"y")
    assert toolchain.check_unpacked(dest) == ["changed: tool"]
