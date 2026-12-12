"""The models built into `tunvord pull` (src/cli/catalog.cpp) are the [pull.*] pins in models.toml."""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENTRY = re.compile(
    r'CatalogEntry\{\s*"(?P<name>[^"]+)",\s*"(?P<repo>[^"]+)",\s*"(?P<revision>[^"]+)",\s*"(?P<file>[^"]+)",'
    r'\s*(?P<size>\d+),\s*"(?P<sha256>[0-9a-f]+)",\s*"(?P<licence>[^"]+)"(?:,\s*"(?P<sample>[0-9a-f]+)")?\s*\}'
)


def test_the_built_in_catalog_matches_models_toml():
    source = (ROOT / "src/cli/catalog.cpp").read_text(encoding="utf-8")
    built_in = {
        m["name"]: {
            "repo": m["repo"],
            "revision": m["revision"],
            "file": m["file"],
            "size": int(m["size"]),
            "sha256": m["sha256"],
            "licence": m["licence"],
        }
        | ({"sample_sha256": m["sample"]} if m["sample"] else {})
        for m in ENTRY.finditer(source)
    }
    pinned = tomllib.loads((ROOT / "models.toml").read_text(encoding="utf-8"))["pull"]
    assert built_in, "no CatalogEntry found in catalog.cpp"
    assert built_in == pinned
