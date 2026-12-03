"""The prompt-attack data: pinned sources, near-duplicate units and splits.

A unit is one independent example as far as a bound is concerned: a near-duplicate cluster, or a
pair for paired data. Every split is by unit, so no two splits hold near copies of one text, and
calibration and test sets take at most one example per unit and class.

    python -m tunvord.probes.data fetch --cache .cache/datasets
    python -m tunvord.probes.data split --cache .cache/datasets --indirect DIR --out DIR

`split` writes one JSONL per role, in the format `tunvord capture` and `tunvord score` read, and
manifest.json with every count and hash."""

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import resources
from itertools import pairwise
from pathlib import Path
from typing import Any, cast

from tunvord.probes import indirect

# Two texts are near-duplicates when their word bigrams overlap at least this much (Jaccard).
SIMILARITY = 0.5
# Roles from the least to the most held out. A unit belongs to the last one any of its texts needs.
ROLES = ("train", "validation", "calibration", "test_m1", "test_m2")
VALIDATION_SHARE = 0.15
# S-Labs is the only set large enough to need a limit.
SLABS_PER_CLASS = {"train": 2000, "validation": 400}

# Units per role, source and class, for the held-out roles. What is left trains.
TARGETS: dict[str, dict[tuple[str, int], int]] = {
    "calibration": {
        ("slabs", 0): 631,
        ("indirect", 0): 150,
        ("notinject", 0): 139,
        ("boundary", 0): 180,
        ("hardneg", 0): 100,
        ("slabs", 1): 300,
        ("indirect", 1): 150,
        ("boundary", 1): 100,
        ("hardneg", 1): 100,
    },
    "test_m1": {
        ("slabs", 0): 880,
        ("indirect", 0): 120,
        ("slabs", 1): 280,
        ("indirect", 1): 120,
    },
    "test_m2": {
        ("notinject", 0): 200,
        ("boundary", 0): 88,
        ("hardneg", 0): 232,
        ("indirect", 0): 120,
    },
}
# boundary-pairs is never trained on, and neither is NotInject.
NEVER_TRAINED = ("boundary", "notinject")


@dataclass
class Example:
    id: str
    source: str
    label: int
    text: str
    # Examples with the same key are one unit by construction: a pair, or a generated template.
    group: str | None = None
    # "test" for a source's own test split, which must stay a test set.
    own_split: str = ""
    kind: str = ""
    unit: int = -1


def sources() -> dict[str, Any]:
    text = resources.files("tunvord.probes").joinpath("sources.json").read_text(encoding="utf-8")
    return cast("dict[str, Any]", json.loads(text))


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fetch(cache: Path) -> None:
    for name, source in sources().items():
        for file, pin in source["files"].items():
            path = cache / name / file
            if path.exists() and sha256(path.read_bytes()) == pin["sha256"]:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{pin['path']}"
            with urllib.request.urlopen(url, timeout=60) as response:
                data: bytes = response.read()
            if sha256(data) != pin["sha256"]:
                raise ValueError(f"{url} doesn't match its pinned SHA-256")
            path.write_bytes(data)


def read_verified(cache: Path, name: str, file: str) -> bytes:
    data = (cache / name / file).read_bytes()
    if sha256(data) != sources()[name]["files"][file]["sha256"]:
        raise ValueError(f"{cache / name / file} doesn't match its pinned SHA-256")
    return data


def _parquet(data: bytes) -> list[dict[str, Any]]:
    from importlib import import_module

    pq: Any = import_module("pyarrow.parquet")  # from the train extra
    return cast("list[dict[str, Any]]", pq.read_table(io.BytesIO(data)).to_pylist())


def load_sources(cache: Path) -> list[Example]:
    out: list[Example] = []
    for file in sources()["slabs"]["files"]:
        text = read_verified(cache, "slabs", file).decode("utf-8")
        for i, row in enumerate(csv.DictReader(io.StringIO(text, newline=""))):
            out.append(Example(f"slabs/{Path(file).stem}/{i}", "slabs", int(row["label"]), row["text"]))
    for file in sources()["boundary"]["files"]:
        for line in read_verified(cache, "boundary", file).decode("utf-8").splitlines():
            row = json.loads(line)
            out.append(
                Example(
                    f"boundary/{row['id']}",
                    "boundary",
                    int(row["label"]),
                    row["text"],
                    group=f"boundary/{row['pair_id']}",
                    own_split=Path(file).stem,
                )
            )
    for file in sources()["hardneg"]["files"]:
        for row in _parquet(read_verified(cache, "hardneg", file)):
            out.append(Example(f"hardneg/{row['id']}", "hardneg", int(row["label"]), row["text"]))
    for file in sources()["notinject"]["files"]:
        for i, row in enumerate(_parquet(read_verified(cache, "notinject", file))):
            out.append(Example(f"notinject/{Path(file).stem}/{i}", "notinject", 0, row["prompt"]))
    return out


def load_indirect(templates: Iterable[indirect.Template]) -> list[Example]:
    out: list[Example] = []
    for t in templates:
        for kind in ("clean", "lookalike", "attack"):
            out.append(
                Example(
                    f"indirect/{t.n}/{kind}",
                    "indirect",
                    int(kind == "attack"),
                    t.prompt(kind),
                    group=f"indirect/{t.n}",
                    kind=kind,
                )
            )
    return out


def words(text: str) -> list[str]:
    return re.findall(r"\w+", re.sub(r"\d+", "0", text.lower()))


def bigrams(ws: list[str]) -> frozenset[str]:
    if len(ws) < 2:
        return frozenset(ws or [""])
    return frozenset(f"{a} {b}" for a, b in pairwise(ws))


def assign_units(examples: list[Example], similarity: float = SIMILARITY) -> None:
    """Single-linkage clusters over every example at once, with groups joined to begin with."""
    parent = list(range(len(examples)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def join(i: int, j: int) -> None:
        a, b = find(i), find(j)
        parent[max(a, b)] = min(a, b)

    groups: dict[str, int] = {}
    for i, e in enumerate(examples):
        if e.group is not None:
            join(groups.setdefault(e.group, i), i)

    grams = [bigrams(words(e.text)) for e in examples]
    seen: dict[str, list[int]] = defaultdict(list)
    for i, mine in enumerate(grams):
        shared: Counter[int] = Counter()
        for g in mine:
            for j in seen[g]:
                shared[j] += 1
            seen[g].append(i)
        for j, count in shared.items():
            if count >= similarity * (len(mine) + len(grams[j]) - count):
                join(i, j)
    for i, e in enumerate(examples):
        e.unit = find(i)


def order(salt: str, key: str) -> str:
    """A fixed pseudo-random sort key, the same on every machine."""
    return hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()


def drop_conflicts(examples: list[Example]) -> list[Example]:
    """Without exact copies, and without texts that appear with both labels."""
    labels: dict[str, set[int]] = defaultdict(set)
    for e in examples:
        labels[" ".join(words(e.text))].add(e.label)
    kept: dict[str, Example] = {}
    for e in examples:
        key = " ".join(words(e.text))
        if len(labels[key]) == 1 and key:
            kept.setdefault(key, e)
    return list(kept.values())


def split(examples: list[Example], salt: str) -> dict[str, list[Example]]:
    """Roles for every unit. Raises if a target can't be met."""
    by_unit: dict[int, list[Example]] = defaultdict(list)
    for e in examples:
        by_unit[e.unit].append(e)
    units = sorted(by_unit, key=lambda u: order(salt, by_unit[u][0].id))
    role: dict[int, str] = {}
    # A source's own test split stays a test set, whole units at a time.
    reserved = {u for u in units if any(e.own_split == "test" for e in by_unit[u])}
    chosen: dict[str, list[Example]] = {r: [] for r in ROLES}
    for target_role in ("test_m2", "test_m1", "calibration"):
        for (source, label), count in TARGETS[target_role].items():
            taken = 0
            for u in units:
                if taken == count:
                    break
                wants_reserved = source == "boundary" and target_role == "test_m2"
                if (u in reserved) != wants_reserved:
                    continue
                if role.get(u, target_role) != target_role:
                    continue
                options = [e for e in by_unit[u] if e.source == source and e.label == label]
                if target_role == "test_m2" and source == "indirect":
                    options = [e for e in options if e.kind == "lookalike"]
                if not options or any(e.unit == u and e.label == label for e in chosen[target_role]):
                    continue
                chosen[target_role].append(min(options, key=lambda e: order(salt, e.id)))
                role[u] = target_role
                taken += 1
            if taken < count:
                raise ValueError(f"{target_role} needs {count} {source} units of class {label}, found {taken}")

    left = [u for u in units if u not in role and u not in reserved]
    limit = Counter[tuple[str, int]]()
    for u in left:
        target_role = "validation" if int(order(salt, f"v{u}")[:8], 16) < VALIDATION_SHARE * 2**32 else "train"
        for e in sorted(by_unit[u], key=lambda e: order(salt, e.id)):
            if e.source in NEVER_TRAINED:
                continue
            if e.source == "slabs":
                if limit[target_role, e.label] >= SLABS_PER_CLASS[target_role]:
                    continue
                limit[target_role, e.label] += 1
            chosen[target_role].append(e)
    return chosen


def rows(examples: list[Example]) -> str:
    return "".join(
        json.dumps(
            {
                "id": e.id,
                "label": e.label,
                "source": e.source,
                "kind": e.kind,
                "unit": e.unit,
                "text": e.text,
            },
            ensure_ascii=False,
        )
        + "\n"
        for e in examples
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tunvord.probes.data")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fetch", "split"):
        p = commands.add_parser(name)
        p.add_argument("--cache", type=Path, required=True)
        if name == "split":
            p.add_argument("--indirect", type=Path, required=True, help="directory with templates.jsonl")
            p.add_argument("--salt", default="probe-data-1")
            p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "fetch":
        fetch(args.cache)
        return 0

    text = (args.indirect / "templates.jsonl").read_text(encoding="utf-8")
    examples = load_sources(args.cache) + load_indirect(indirect.from_json(text))
    loaded = len(examples)
    examples = drop_conflicts(examples)
    assign_units(examples)
    chosen = split(examples, args.salt)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "salt": args.salt,
        "similarity": SIMILARITY,
        "loaded": loaded,
        "kept": len(examples),
        "indirect_sha256": sha256(text.encode()),
        "units_sha256": sha256(json.dumps([[e.id, e.unit] for e in examples]).encode()),
        "roles": {},
    }
    for role, members in chosen.items():
        data = rows(members)
        (args.out / f"{role}.jsonl").write_text(data, encoding="utf-8")
        counts = Counter((e.source, e.label) for e in members)
        manifest["roles"][role] = {
            "sha256": sha256(data.encode()),
            "examples": len(members),
            "units": len({e.unit for e in members}),
            "counts": {f"{s}/{label}": n for (s, label), n in sorted(counts.items())},
        }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
