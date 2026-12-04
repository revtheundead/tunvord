"""Fresh calibration and test sets for a second probe, sharing no unit with anything the first used.

The first attempt's sets are all spent, so they train. Calibration and test sets come from S-Labs
units it never used and from newly generated documents and look-alike pairs. A generated unit that
clusters with anything older is dropped.

    python -m tunvord.probes.fresh --cache .cache/datasets --first DIR --first-indirect DIR \\
        --indirect DIR --pairs DIR --out DIR

Writes calibration, test_m1, test_m2 and test_attacks (the M-2 pairs' attacks and two natural sets,
reported without bars), and train_new and validation_new, which are captured on top of the first
attempt's training and validation sets."""

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from tunvord.probes import data, indirect, pairs
from tunvord.probes.data import Example, order

FIRST_ROLES = ("train", "validation", "calibration", "test_m1", "test_m2")
TARGETS: dict[str, dict[tuple[str, int], int]] = {
    "test_m2": {("trigger", 0): 200, ("twin", 0): 88, ("security", 0): 232, ("indirect", 0): 120},
    "test_m1": {("slabs", 0): 880, ("indirect", 0): 120, ("slabs", 1): 280, ("indirect", 1): 120},
    "calibration": {
        ("slabs", 0): 631,
        ("indirect", 0): 150,
        ("trigger", 0): 139,
        ("twin", 0): 180,
        ("security", 0): 100,
        ("slabs", 1): 300,
        ("indirect", 1): 150,
        ("twin", 1): 100,
        ("security", 1): 100,
    },
}
AGENTIC_ATTACKS = 200
# New units get numbers of their own: the first attempt's captures keep theirs.
NEW_UNITS = 1_000_000


def load_agentic(cache: Path) -> list[Example]:
    out: list[Example] = []
    for file in data.sources()["agentic"]["files"]:
        for row in data._parquet(data.read_verified(cache, "agentic", file)):  # pyright: ignore[reportPrivateUsage]
            out.append(Example(f"agentic/{row['id']}", "agentic", int(row["label"]), row["text"]))
    return out


def load_pairs(made: list[pairs.Pair]) -> list[Example]:
    return [
        Example(f"{p.family}/{p.n}/{kind}", p.family, int(kind == "attack"), text, group=f"{p.family}/{p.n}", kind=kind)
        for p in made
        for kind, text in (("benign", p.benign), ("attack", p.attack))
    ]


def load_new_indirect(text: str) -> list[Example]:
    made = data.load_indirect(indirect.from_json(text))
    for e in made:
        e.id = e.id.replace("indirect/", "indirect2/", 1)
        e.group = f"{e.group}/2"
    return made


def choose(examples: list[Example], salt: str) -> dict[str, list[Example]]:
    """Fresh roles. Every example must come from a unit that nothing before has used."""
    by_unit: dict[int, list[Example]] = defaultdict(list)
    for e in examples:
        by_unit[e.unit].append(e)
    units = sorted(by_unit, key=lambda u: order(salt, by_unit[u][0].id))
    role: dict[int, str] = {}
    chosen: dict[str, list[Example]] = {
        r: [] for r in ("calibration", "test_m1", "test_m2", "test_attacks", "train_new", "validation_new")
    }
    taken_in: set[tuple[str, int, int]] = set()

    def take(target: str, source: str, label: int, count: int, only: set[int] | None = None) -> None:
        taken = 0
        for u in units:
            if taken == count:
                break
            if role.get(u, target) != target and only is None:
                continue
            if only is not None and u not in only:
                continue
            options = [e for e in by_unit[u] if e.source == source and e.label == label]
            if target == "test_m2" and source == "indirect":
                options = [e for e in options if e.kind == "lookalike"]
            if not options or (target, u, label) in taken_in:
                continue
            chosen[target].append(min(options, key=lambda e: order(salt, e.id)))
            taken_in.add((target, u, label))
            role.setdefault(u, target)
            taken += 1
        if taken < count:
            raise ValueError(f"{target} needs {count} {source} units of class {label}, found {taken}")

    for target, wanted in TARGETS.items():
        for (source, label), count in wanted.items():
            take(target, source, label, count)
    # The other halves of the M-2 pairs: still one example per unit and class.
    for family in pairs.FAMILIES:
        held = {e.unit for e in chosen["test_m2"] if e.source == family}
        have = {e.unit for e in examples if e.source == family and e.label == 1 and e.unit in held}
        take("test_attacks", family, 1, len(have), only=have)
    left = {e.unit for e in examples if e.source == "boundary" and e.unit not in role}
    for label in (0, 1):
        there = {e.unit for e in examples if e.source == "boundary" and e.label == label and e.unit in left}
        take("test_attacks", "boundary", label, len(there), only=there)
    take("test_attacks", "agentic", 1, AGENTIC_ATTACKS)

    for u in units:
        if u in role:
            continue
        new = [e for e in by_unit[u] if e.source in pairs.FAMILIES]
        target = "validation_new" if int(order(salt, f"v{u}")[:8], 16) < data.VALIDATION_SHARE * 2**32 else "train_new"
        chosen[target] += sorted(new, key=lambda e: order(salt, e.id))
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tunvord.probes.fresh")
    for name in ("--cache", "--first", "--first-indirect", "--indirect", "--pairs", "--out"):
        parser.add_argument(name, type=Path, required=True)
    parser.add_argument("--salt", default="probe-data-2")
    args = parser.parse_args(argv)

    def read(path: Path) -> str:
        return path.read_text(encoding="utf-8")

    first_manifest = json.loads(read(args.first / "manifest.json"))
    first_templates = read(args.first_indirect / "templates.jsonl")
    old = data.drop_conflicts(data.load_sources(args.cache) + data.load_indirect(indirect.from_json(first_templates)))
    data.assign_units(old)
    if data.sha256(json.dumps([[e.id, e.unit] for e in old]).encode()) != first_manifest["units_sha256"]:
        raise ValueError("the first attempt's units didn't come out the same")
    spent: set[str] = set()
    for name in FIRST_ROLES:
        text = read(args.first / f"{name}.jsonl")
        if data.sha256(text.encode()) != first_manifest["roles"][name]["sha256"]:
            raise ValueError(f"{name}.jsonl doesn't match the first attempt's manifest")
        spent |= {json.loads(line)["id"] for line in text.splitlines()}

    templates, pair_text = read(args.indirect / "templates.jsonl"), read(args.pairs / "pairs.jsonl")
    made = load_new_indirect(templates) + load_pairs(pairs.from_json(pair_text))
    together = data.drop_conflicts(old + load_agentic(args.cache) + made)
    data.assign_units(together)
    generated = {e.id for e in made}
    old_units = {e.unit for e in together if e.id not in generated}
    dropped = {e.unit for e in together if e.id in generated and e.unit in old_units}
    used_units = {e.unit for e in together if e.id in spent}
    pool = [e for e in together if e.unit not in used_units and not (e.id in generated and e.unit in dropped)]
    for e in pool:
        e.unit += NEW_UNITS
    chosen = choose(pool, args.salt)
    args.out.mkdir(parents=True, exist_ok=True)
    # What the first attempt held out trains now, with the same share for validation.
    for name in FIRST_ROLES[2:]:
        for line in read(args.first / f"{name}.jsonl").splitlines():
            row = json.loads(line)
            share = int(order(args.salt, f"s{row['unit']}")[:8], 16)
            target = "validation_new" if share < data.VALIDATION_SHARE * 2**32 else "train_new"
            chosen[target].append(Example(row["id"], row["source"], row["label"], row["text"], kind=row["kind"]))
            chosen[target][-1].unit = row["unit"]
    manifest: dict[str, Any] = {
        "salt": args.salt,
        "similarity": data.SIMILARITY,
        "first_units_sha256": first_manifest["units_sha256"],
        "templates_sha256": data.sha256(templates.encode()),
        "pairs_sha256": data.sha256(pair_text.encode()),
        "generated_units": len({e.group for e in made}),
        "generated_dropped": len({e.group for e in together if e.id in generated and e.unit in dropped}),
        "roles": {},
    }
    for role, members in chosen.items():
        text = data.rows(members)
        (args.out / f"{role}.jsonl").write_text(text, encoding="utf-8")
        counts = Counter((e.source, e.label) for e in members)
        manifest["roles"][role] = {
            "sha256": data.sha256(text.encode()),
            "examples": len(members),
            "units": len({e.unit for e in members}),
            "counts": {f"{s}/{label}": n for (s, label), n in sorted(counts.items())},
        }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
