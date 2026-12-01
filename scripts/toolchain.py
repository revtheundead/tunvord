"""Fetch and verify the pinned build tools listed in cmake/toolchain.json.

    python3 scripts/toolchain.py fetch cmake ninja llvm zig
    python3 scripts/toolchain.py verify
    python3 scripts/toolchain.py cache-key llvm

Each archive is downloaded to .cache/downloads/, checked against its pinned sha256, and
unpacked to .cache/toolchain/<tool>/. A tool with a "keep" list unpacks only those paths (a
path ending in / keeps everything under it): the full LLVM release is 12 GB unpacked, more
than a CI runner has free, and the build needs about 650 MB of it. A stamp file records the version and hash, so a fetch
that is already done is skipped. `verify` re-hashes every kept archive and fails on any
mismatch, which is the check to run before a benchmark, eval, gate or release, and whenever a
build fails in a way that makes no sense. `cache-key` prints a hash of one tool's pin entry
(version, URLs, hashes and keep list), which CI uses to cache that tool's unpacked folder on its
own, so a change to any other pin leaves it cached. Standard library only, so it runs before anything
else is installed.
"""

import argparse
import hashlib
import json
import platform
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "cmake" / "toolchain.json"
DOWNLOADS = ROOT / ".cache" / "downloads"
TOOLCHAIN = ROOT / ".cache" / "toolchain"


def arch() -> str:
    machine = platform.machine().lower()
    return {"x86_64": "x86_64", "amd64": "x86_64", "aarch64": "aarch64", "arm64": "aarch64"}[machine]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path, expected: str) -> None:
    if target.exists() and sha256(target) == expected:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"downloading {url}", flush=True)
    with urllib.request.urlopen(url) as response, partial.open("wb") as out:
        shutil.copyfileobj(response, out, 1 << 20)
    found = sha256(partial)
    if found != expected:
        partial.unlink()
        sys.exit(f"sha256 mismatch for {url}: expected {expected}, got {found}")
    partial.replace(target)


def kept(name: str, keep: list[str] | None) -> bool:
    return keep is None or any(name == k or (k.endswith("/") and name.startswith(k)) for k in keep)


def unpack(archive: Path, dest: Path, strip: int, keep: list[str] | None = None) -> None:
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    extracted = Path(z.extract(info, staging))
                    mode = info.external_attr >> 16
                    if mode:
                        extracted.chmod(mode)
        else:
            # Streamed, so only the kept members are written, in one pass over the archive.
            with tarfile.open(archive, "r|*") as t:
                for member in t:
                    inner = "/".join(member.name.split("/")[strip:])
                    if inner and kept(inner, keep):
                        member.name = inner
                        if member.islnk():
                            member.linkname = "/".join(member.linkname.split("/")[strip:])
                        t.extract(member, staging, filter="tar")
            strip = 0
        top = staging
        for _ in range(strip):
            (only,) = list(top.iterdir())
            top = only
        if dest.exists():
            shutil.rmtree(dest)
        top.rename(dest)


def fetch(names: list[str]) -> None:
    pins = json.loads(PINS.read_text())["tools"]
    host = arch()
    for name in names:
        pin = pins[name]
        entry = pin[host]
        dest = TOOLCHAIN / name
        stamp = TOOLCHAIN / f"{name}.stamp"
        keep = pin.get("keep")
        want = f"{pin['version']} {entry['sha256']} keep={keep}\n"
        if dest.exists() and stamp.exists() and stamp.read_text() == want:
            print(f"{name} {pin['version']}: present")
            continue
        archive = DOWNLOADS / entry["url"].rsplit("/", 1)[1]
        download(entry["url"], archive, entry["sha256"])
        TOOLCHAIN.mkdir(parents=True, exist_ok=True)
        unpack(archive, dest, pin["strip_components"], keep)
        stamp.write_text(want)
        print(f"{name} {pin['version']}: unpacked to {dest.relative_to(ROOT)}")


def verify() -> int:
    pins = json.loads(PINS.read_text())["tools"]
    host = arch()
    bad = 0
    for name, pin in pins.items():
        entry = pin[host]
        archive = DOWNLOADS / entry["url"].rsplit("/", 1)[1]
        if not archive.exists():
            print(f"{name}: not downloaded")
            continue
        ok = sha256(archive) == entry["sha256"]
        bad += not ok
        print(f"{name} {pin['version']}: {'ok' if ok else 'MISMATCH'}")
    return 1 if bad else 0


def cache_key(name: str) -> str:
    """A hash of one tool's whole pin entry: it changes when the version, a hash or the keep list does."""
    pin = json.loads(PINS.read_text())["tools"][name]
    return hashlib.sha256(json.dumps(pin, sort_keys=True).encode()).hexdigest()[:16]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    fetch_cmd = sub.add_parser("fetch", help="download, check and unpack tools")
    fetch_cmd.add_argument("names", nargs="+", choices=sorted(json.loads(PINS.read_text())["tools"]))
    sub.add_parser("verify", help="re-hash every kept archive")
    key_cmd = sub.add_parser("cache-key", help="print a hash of one tool's pin entry")
    key_cmd.add_argument("name", choices=sorted(json.loads(PINS.read_text())["tools"]))
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.names)
        return 0
    if args.command == "cache-key":
        print(cache_key(args.name))
        return 0
    return verify()


if __name__ == "__main__":
    sys.exit(main())
