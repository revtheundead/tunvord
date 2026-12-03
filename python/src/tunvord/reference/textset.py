"""The correctness text set: token windows drawn from pinned public-domain books.

Each book's text between Project Gutenberg's start and end markers is tokenized whole with
Qwen3's pinned Hugging Face tokenizer, and `per_book` windows of `window` tokens are drawn at
offsets from a seed. A run takes its seed from the commit that fixed its bars, so the windows
can't be chosen after seeing results. Both the engine and transformers then run on the same
token ids, so the check doesn't depend on the engine's own tokenizer.
"""

import re
import tomllib
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from tunvord.reference import PinnedFile, check_file

_START = re.compile(r"\*\*\* ?START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK[^\n]*\n")
_END = re.compile(r"\*\*\* ?END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK")


@dataclass(frozen=True)
class Book:
    key: str
    language: str
    url: str
    encoding: str
    pin: PinnedFile


@dataclass(frozen=True)
class TextSet:
    window: int
    per_book: int
    books: tuple[Book, ...]


@dataclass(frozen=True)
class Window:
    book: str
    offset: int
    tokens: npt.NDArray[np.int64]


def load_textset(models_toml: Path, key: str = "correctness") -> TextSet:
    entry = tomllib.loads(models_toml.read_text(encoding="utf-8"))["textset"][key]
    books = tuple(
        Book(
            name,
            str(b["language"]),
            str(b["url"]),
            str(b["encoding"]),
            PinnedFile(name, int(b["size"]), str(b["sha256"])),
        )
        for name, b in entry["books"].items()
    )
    return TextSet(int(entry["window"]), int(entry["per_book"]), books)


def fetch(textset: TextSet, folder: Path) -> dict[str, Path]:
    """Downloads any missing book into folder and checks every one against its pin."""
    folder.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for book in textset.books:
        path = folder / f"{book.key}.txt"
        if not path.exists():
            with urllib.request.urlopen(book.url) as response:
                path.write_bytes(response.read())
        check_file(path, book.pin)
        paths[book.key] = path
    return paths


def body(raw: bytes, encoding: str) -> str:
    """The book's text between Gutenberg's markers, with newlines normalised to \\n."""
    text = raw.decode(encoding).replace("\r\n", "\n")
    start = _START.search(text)
    end = _END.search(text)
    if start is None or end is None or end.start() <= start.end():
        raise ValueError("Project Gutenberg start and end markers not found")
    return text[start.end() : end.start()].strip()


def seed_from_commit(commit: str) -> int:
    """The seed for a run: the first 8 hex digits of the development hash of the commit that fixed its bars."""
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"expected a full commit hash, got {commit!r}")
    return int(commit[:8], 16)


def windows(textset: TextSet, paths: dict[str, Path], token_ids: Callable[[str], list[int]], seed: int) -> list[Window]:
    """Every window of the set, book by book in pin order, offsets ascending within a book."""
    rng = np.random.Generator(np.random.PCG64(seed))
    out: list[Window] = []
    for book in textset.books:
        ids = np.asarray(token_ids(body(paths[book.key].read_bytes(), book.encoding)), dtype=np.int64)
        if ids.size < textset.window:
            raise ValueError(f"{book.key} is shorter than one window")
        offsets = np.sort(rng.integers(0, ids.size - textset.window + 1, size=textset.per_book))
        out.extend(Window(book.key, int(o), ids[o : o + textset.window].copy()) for o in offsets)
    return out
