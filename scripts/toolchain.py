"""Fetch and verify the pinned build tools listed in cmake/toolchain.json.

    python3 scripts/toolchain.py fetch cmake ninja llvm zig
    python3 scripts/toolchain.py verify
    python3 scripts/toolchain.py cache-key llvm

Each archive is downloaded to .cache/downloads/, checked against its pinned sha256, and
unpacked to .cache/toolchain/<tool>/. A tool with a "keep" list unpacks only those paths (a
path ending in / keeps everything under it): the full LLVM release is 12 GB unpacked, more
than a CI runner has free, and the build needs about 650 MB of it. A stamp file records the version and hash, so a fetch
that is already done is skipped. Unpacking also writes a manifest into the tool's folder, with
the sha256 of every file as it came out of the archive. `verify` re-hashes every kept archive
and every unpacked file, and fails on a mismatch, a missing or extra file, or a missing
manifest (bytecode in __pycache__ is not checked). That is the check to run before a benchmark,
eval, gate or release, and whenever a build fails in a way that makes no sense. `cache-key` prints a hash of one
tool's pin entry (version, URLs, hashes and keep list), which CI uses to cache that tool's unpacked folder on its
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
from typing import IO

ROOT = Path(__file__).resolve().parents[1]
PINS = ROOT / "cmake" / "toolchain.json"
DOWNLOADS = ROOT / ".cache" / "downloads"
TOOLCHAIN = ROOT / ".cache" / "toolchain"
MANIFEST = ".manifest.json"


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


def write_hashed(source: IO[bytes], target: Path) -> str:
    """Copy `source` to `target`; the hash is of the archive's bytes, not of what the disk kept."""
    digest = hashlib.sha256()
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as out:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
            out.write(block)
    return digest.hexdigest()


def unpack(archive: Path, dest: Path, strip: int, keep: list[str] | None = None) -> None:
    manifest: dict[str, str] = {}
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp)
        if archive.suffix == ".zip":
            with zipfile.ZipFile(archive) as z:
                for info in z.infolist():
                    if info.is_dir():
                        z.extract(info, staging)
                        continue
                    extracted = Path(z.extract(info, staging))
                    with z.open(info) as source:
                        digest = write_hashed(source, extracted)
                    inner = "/".join(str(extracted.relative_to(staging)).split("/")[strip:])
                    manifest[inner] = digest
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
                        if member.isreg():
                            # Checked and given its mode by the same filter that extract() uses.
                            safe = tarfile.tar_filter(member, str(staging))
                            source = t.extractfile(member)
                            if source is None:
                                sys.exit(f"{archive.name}: {member.name} has no data")
                            target = staging / safe.name
                            manifest[safe.name] = write_hashed(source, target)
                            if safe.mode is not None:
                                target.chmod(safe.mode & 0o7777)
                            continue
                        t.extract(member, staging, filter="tar")
                        if member.issym():
                            manifest[inner] = f"link:{member.linkname}"
                        elif member.islnk():
                            manifest[inner] = manifest[member.linkname]
            strip = 0
        top = staging
        for _ in range(strip):
            (only,) = list(top.iterdir())
            top = only
        (top / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, indent=0) + "\n")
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


def check_unpacked(dest: Path) -> list[str]:
    """Every way an unpacked tool differs from its manifest; empty when it matches."""
    path = dest / MANIFEST
    if not path.is_file():
        return ["no manifest: remove the stamp and fetch again"]
    try:
        manifest = json.loads(path.read_bytes())
    except ValueError:
        return ["the manifest is damaged: remove the stamp and fetch again"]
    problems: list[str] = []
    for name, want in manifest.items():
        target = dest / name
        if want.startswith("link:"):
            if not target.is_symlink() or str(target.readlink()) != want[len("link:") :]:
                problems.append(f"changed link: {name}")
        elif target.is_symlink() or not target.is_file():
            problems.append(f"missing: {name}")
        elif sha256(target) != want:
            problems.append(f"changed: {name}")
    for target in dest.rglob("*"):
        name = target.relative_to(dest).as_posix()
        known = name in manifest or name == MANIFEST or "__pycache__" in target.parts
        if not known and (target.is_symlink() or target.is_file()):
            problems.append(f"not from the archive: {name}")
    return problems


def verify() -> int:
    pins = json.loads(PINS.read_text())["tools"]
    host = arch()
    bad = 0
    for name, pin in pins.items():
        entry = pin[host]
        archive = DOWNLOADS / entry["url"].rsplit("/", 1)[1]
        if archive.exists():
            ok = sha256(archive) == entry["sha256"]
            bad += not ok
            print(f"{name} {pin['version']}: archive {'ok' if ok else 'MISMATCH'}")
        else:
            print(f"{name}: no archive kept")
        if (TOOLCHAIN / name).exists():
            problems = check_unpacked(TOOLCHAIN / name)
            bad += bool(problems)
            print(f"{name} {pin['version']}: unpacked {'MISMATCH' if problems else 'ok'}")
            for problem in problems:
                print(f"  {problem}")
        else:
            print(f"{name}: not unpacked")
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
    sub.add_parser("verify", help="re-hash every kept archive and every unpacked file")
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
