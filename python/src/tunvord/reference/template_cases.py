"""Chat templates rendered by transformers' apply_chat_template, as committed test fixtures.

    uv run --extra reference python -m tunvord.reference.template_cases

Writes tests/fixtures/template-cases.gguf, which holds, for Qwen3 and Qwen2.5 (pinned in
models.toml): each template's source; each corpus case's inputs as JSON; the rendered text, or
the error transformers raised; and, for Qwen3, the token ids its tokenizer gives the rendered
text. Those ids are what the engine must produce for "benign" cases, where no input contains
control-token text. For the others, the engine deliberately differs: input text never becomes a
control token.
"""

import importlib
import json
import sys
from importlib.resources import files
from pathlib import Path
from typing import Any

from tunvord.reference import check_file, load_model

TEMPLATES = {"qwen3": "qwen3-0_6b", "qwen2_5": "qwen2_5-0_5b-instruct"}


def corpus() -> list[dict[str, Any]]:
    data = json.loads(files("tunvord.reference").joinpath("template_corpus.json").read_text(encoding="utf-8"))
    return [dict(case) for case in data["cases"]]


def snapshot(models_toml: Path, key: str, cache: Path) -> Path:
    """Downloads and checks the pinned tokenizer files, and returns their folder."""
    hub: Any = importlib.import_module("huggingface_hub")
    model = load_model(models_toml, key)
    folder: Path | None = None
    for pin in model.files:
        if pin.name in ("tokenizer.json", "tokenizer_config.json", "config.json"):
            path = Path(hub.hf_hub_download(model.repo, pin.name, revision=model.revision, cache_dir=str(cache)))
            check_file(path, pin)
            folder = path.parent
    assert folder is not None
    return folder


def render(tokenizer: Any, case: dict[str, Any]) -> tuple[str, str]:
    """(rendered text, "") or ("", the error transformers raised)."""
    kwargs = {k: v for k, v in case.items() if k not in ("benign", "messages")}
    try:
        return tokenizer.apply_chat_template(case["messages"], tokenize=False, **kwargs), ""
    except Exception as e:  # the template's own errors are part of what is compared
        return "", f"{type(e).__name__}: {e}"


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m tunvord.reference.template_cases", description=__doc__)
    parser.add_argument("--models", type=Path, default=Path("models.toml"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/hf"))
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures"))
    args = parser.parse_args(argv)
    transformers: Any = importlib.import_module("transformers")
    gguf: Any = importlib.import_module("gguf")

    cases = corpus()
    path = args.out / "template-cases.gguf"
    w = gguf.GGUFWriter(str(path), "template-cases")
    w.add_array("templates", list(TEMPLATES))
    w.add_array(
        "cases.input", [json.dumps({k: v for k, v in c.items() if k != "benign"}, ensure_ascii=False) for c in cases]
    )
    w.add_array("cases.benign", [bool(c["benign"]) for c in cases])
    for name, key in TEMPLATES.items():
        tokenizer = transformers.AutoTokenizer.from_pretrained(snapshot(args.models, key, args.cache))
        w.add_string(f"template.{name}", tokenizer.chat_template)
        for i, case in enumerate(cases):
            text, error = render(tokenizer, case)
            w.add_string(f"expected.{name}.{i}.text", text)
            w.add_string(f"expected.{name}.{i}.error", error)
            if name == "qwen3" and not error:
                ids = tokenizer(text, add_special_tokens=False)["input_ids"]
                w.add_array(f"expected.{name}.{i}.ids", list(ids) or [-1])
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"wrote {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
