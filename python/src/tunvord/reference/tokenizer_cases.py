"""Token ids from Hugging Face `tokenizers` for the tokenizer corpus, as committed test fixtures.

    uv run --extra reference python -m tunvord.reference.tokenizer_cases

Writes tests/fixtures/tokenizer-tiny-cases.gguf and tokenizer-qwen3-cases.gguf. Each holds the
corpus texts and, per text, the ids in two modes:
- `parse`: added tokens in the text are matched, as transformers does by default;
- `as_text`: every character is ordinary text. Hugging Face's own switch for this only covers
  tokens marked special (Qwen's <think> would still match), so these ids come from the same
  tokenizer with its added tokens removed, which leaves the plain BPE the engine's mode means.

The tiny tokenizer is Qwen3's tokenizer.json with the tiny model's vocabulary swapped in, so
every other setting (normaliser, pre-tokenizer, decoder) is the same.

    uv run --extra reference python -m tunvord.reference.tokenizer_cases --real .cache/tokenizer-real.gguf

writes Qwen3's ids for real text instead: the pinned books of the correctness text set, whole, as
they are and fully decomposed (NFD, so accents are split and the normaliser has work), a sample
of pinned chat messages, and this repository's own C++ and Python as code. The books and messages
are never committed, so neither is it.
"""

import copy
import gzip
import importlib
import json
import subprocess
import sys
import tomllib
import unicodedata
import urllib.request
from importlib.resources import files
from pathlib import Path
from typing import Any

from tunvord.reference import PinnedFile, check_file, load_model
from tunvord.reference.textset import body, fetch, load_textset

QWEN3_TOKENIZER = "tokenizer.json"


def corpus() -> list[str]:
    data = json.loads(files("tunvord.reference").joinpath("tokenizer_corpus.json").read_text(encoding="utf-8"))
    return [str(t) for t in data["texts"]]


def qwen3_tokenizer_json(models_toml: Path, cache: Path) -> dict[str, Any]:
    hub: Any = importlib.import_module("huggingface_hub")
    model = load_model(models_toml, "qwen3-0_6b")
    pin = next(f for f in model.files if f.name == QWEN3_TOKENIZER)
    path = Path(hub.hf_hub_download(model.repo, pin.name, revision=model.revision, cache_dir=str(cache)))
    check_file(path, pin)
    return json.loads(path.read_text(encoding="utf-8"))


def tiny_tokenizer_json(qwen3: dict[str, Any]) -> dict[str, Any]:
    testdata: Any = importlib.import_module("tunvord.testdata")
    tokens, _, merges = testdata.tiny_vocab()
    n_normal = len(tokens) - len(testdata.SPECIAL_TOKENS)
    tiny = copy.deepcopy(qwen3)
    tiny["model"]["vocab"] = {t: i for i, t in enumerate(tokens[:n_normal])}
    tiny["model"]["merges"] = [m.split(" ") for m in merges]
    template = qwen3["added_tokens"][0]
    tiny["added_tokens"] = [
        {**template, "id": n_normal + i, "content": t, "special": t.startswith("<|")}
        for i, t in enumerate(testdata.SPECIAL_TOKENS)
    ]
    return tiny


def ids_for(tokenizer_json: dict[str, Any], texts: list[str]) -> tuple[list[list[int]], list[list[int]]]:
    tokenizers: Any = importlib.import_module("tokenizers")
    parse = tokenizers.Tokenizer.from_str(json.dumps(tokenizer_json))
    plain_json: dict[str, Any] = {**tokenizer_json, "added_tokens": []}
    as_text = tokenizers.Tokenizer.from_str(json.dumps(plain_json))
    return (
        [list(parse.encode(t, add_special_tokens=False).ids) for t in texts],
        [list(as_text.encode(t, add_special_tokens=False).ids) for t in texts],
    )


def write_cases(path: Path, texts: list[str], parse: list[list[int]], as_text: list[list[int]]) -> None:
    gguf: Any = importlib.import_module("gguf")
    w = gguf.GGUFWriter(str(path), "tokenizer-cases")
    w.add_array("cases.text", texts)
    for i, (p, t) in enumerate(zip(parse, as_text, strict=True)):
        # An empty array has no element type to infer, so empty id lists are written as [-1].
        w.add_array(f"cases.{i}.parse", p or [-1])
        w.add_array(f"cases.{i}.as_text", t or [-1])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def pieces(text: str, size: int) -> list[str]:
    """The text in parts of about `size` characters, cut after a newline."""
    out: list[str] = []
    start = 0
    while start < len(text):
        end = text.find("\n", start + size)
        end = len(text) if end < 0 else end + 1
        out.append(text[start:end])
        start = end
    return out


def chat_messages(models_toml: Path, folder: Path) -> list[str]:
    """Every `every`th message of the pinned chat file, downloaded if missing and checked."""
    pin = tomllib.loads(models_toml.read_text(encoding="utf-8"))["textset"]["chat"]
    path = folder / str(pin["file"])
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{pin['repo']}/resolve/{pin['revision']}/{pin['file']}"
        with urllib.request.urlopen(url) as response:
            path.write_bytes(response.read())
    check_file(path, PinnedFile(path.name, int(pin["size"]), str(pin["sha256"])))
    with gzip.open(path, "rt", encoding="utf-8") as lines:
        texts = [str(json.loads(line)["text"]) for line in lines]
    return texts[:: int(pin["every"])]


def real_texts(models_toml: Path, books: Path) -> list[str]:
    textset = load_textset(models_toml)
    paths = fetch(textset, books)
    texts: list[str] = []
    for book in textset.books:
        text = body(paths[book.key].read_bytes(), book.encoding)
        for form in (text, unicodedata.normalize("NFD", text)):
            texts += pieces(form, 20000)
    texts += chat_messages(models_toml, books)
    listed = subprocess.run(
        ["git", "ls-files", "src/*.cpp", "src/*.hpp", "python/*.py"], capture_output=True, text=True, check=True
    )
    texts += [Path(name).read_text(encoding="utf-8") for name in listed.stdout.split()]
    return [t for t in texts if t]


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m tunvord.reference.tokenizer_cases", description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models.toml"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/hf"))
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures"))
    parser.add_argument("--real", type=Path, default=None, help="write ids for real text to this file instead")
    parser.add_argument("--books", type=Path, default=Path(".cache/books"))
    args = parser.parse_args(argv)
    texts = corpus()
    qwen3 = qwen3_tokenizer_json(args.models, args.cache)
    if args.real is not None:
        texts = real_texts(args.models, args.books)
        parse, as_text = ids_for(qwen3, texts)
        write_cases(args.real, texts, parse, as_text)
        print(f"wrote {args.real}: {len(texts)} texts, {sum(map(len, texts))} characters, {sum(map(len, parse))} ids")
        return 0
    for name, tokenizer_json in (("tiny", tiny_tokenizer_json(qwen3)), ("qwen3", qwen3)):
        parse, as_text = ids_for(tokenizer_json, texts)
        path = args.out / f"tokenizer-{name}-cases.gguf"
        write_cases(path, texts, parse, as_text)
        print(f"wrote {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
