"""scripts/toolchain.py unpacks only the kept paths, symlinks included, with the top folder stripped."""

import io
import json
import tarfile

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
    found = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file() or p.is_symlink())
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
