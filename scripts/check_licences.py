"""Every pinned third-party library has a licence row in DEPENDENCIES.md.

    python3 scripts/check_licences.py [ROOT]

Reads the FetchContent_Declare names in cmake/deps.cmake and requires a row in
DEPENDENCIES.md whose first cell is that name in backticks, with a non-empty licence cell.
Exits 1 on any missing row.
"""

import re
import sys
from pathlib import Path

DECLARE = re.compile(r"FetchContent_Declare\(\s*(\w+)")


def licence_rows(text: str) -> dict[str, str]:
    """{name: licence} from markdown table rows whose first cell is a backticked name."""
    rows: dict[str, str] = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) >= 3 and (m := re.fullmatch(r"`([\w.+-]+)`", cells[0])):
            rows[m.group(1)] = cells[2]
    return rows


def problems(root: Path) -> list[str]:
    declared = DECLARE.findall((root / "cmake" / "deps.cmake").read_text())
    rows = licence_rows((root / "DEPENDENCIES.md").read_text())
    return [
        f"{name}: pinned in cmake/deps.cmake with no licence row in DEPENDENCIES.md"
        for name in declared
        if not rows.get(name)
    ]


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    found = problems(root)
    for line in found:
        print(line, file=sys.stderr)
    print(f"Licences: {len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
