"""Keep C++23 features that aren't on the project's list out of the code.

    python3 scripts/check_cxx_features.py [ROOT]

The code compiles in C++23 mode, but uses only the C++23 features on the list below, each
of which passes tests/unit/cxx23/cxx23_features_test.cpp on all four toolchains. This scans
src/, tests/ and bench/ for the C++23 additions that are not on the list and exits 1 on any
use. A feature joins ALLOWED only after it passes that test everywhere.
"""

import re
import sys
from pathlib import Path

ALLOWED = ("std::expected", "std::unexpected", "std::unreachable", "std::to_underlying", "std::byteswap")

# C++23 additions not on the list: (what, pattern).
NOT_ALLOWED = [
    ("<print> / std::print", r"#\s*include\s*<print>|\bstd::println?\b"),
    ("<generator>", r"#\s*include\s*<generator>|\bstd::generator\b"),
    ("<flat_map> / <flat_set>", r"#\s*include\s*<flat_(?:map|set)>|\bstd::flat_(?:multi)?(?:map|set)\b"),
    ("<mdspan>", r"#\s*include\s*<mdspan>|\bstd::mdspan\b"),
    ("<stacktrace>", r"#\s*include\s*<stacktrace>|\bstd::(?:basic_)?stacktrace\b"),
    ("<spanstream>", r"#\s*include\s*<spanstream>|\bstd::\w*spanstream\b"),
    ("std::move_only_function", r"\bstd::move_only_function\b"),
    ("std::out_ptr / inout_ptr", r"\bstd::(?:in)?out_ptr\b"),
    ("std::start_lifetime_as", r"\bstd::start_lifetime_as\b"),
    ("std::forward_like", r"\bstd::forward_like\b"),
    ("std::ranges::to", r"\bstd::ranges::to\b"),
    ("C++23 range algorithms", r"\bstd::ranges::(?:fold_\w+|contains\w*|starts_with|ends_with|find_last\w*|iota)\b"),
    (
        "C++23 views",
        r"\bstd::(?:ranges::)?views::(?:zip\w*|enumerate|chunk\w*|slide|stride|cartesian_product|"
        r"adjacent\w*|pairwise\w*|join_with|as_const|as_rvalue|repeat)\b",
    ),
    ("std::is_scoped_enum", r"\bstd::is_scoped_enum\w*\b"),
    ("explicit object parameters (deducing this)", r"\(\s*this\s+(?:auto|const\s+auto|[A-Z]\w*)\b"),
    ("if consteval", r"\bif\s+!?\s*consteval\b"),
    ("[[assume]]", r"\[\[\s*assume\b"),
    ("auto(x) decay-copy", r"\bauto\s*\{\s*\w+\s*\}|\bauto\s*\(\s*\w+\s*\)\s*[;,)]"),
    ("static operator()", r"\bstatic\s+[\w:<>]+\s+operator\s*\(\s*\)"),
    ("#elifdef / #elifndef / #warning", r"#\s*(?:elifn?def|warning)\b"),
    ("size_t literal suffix uz", r"\b\d+(?:uz|UZ|zu|ZU|z|Z)\b"),
]
SCANNED = ("src", "tests", "bench")
SUFFIXES = {".cpp", ".hpp", ".cc", ".h"}


def problems(root: Path) -> list[str]:
    compiled = [(what, re.compile(pattern)) for what, pattern in NOT_ALLOWED]
    found: list[str] = []
    for folder in SCANNED:
        for path in sorted((root / folder).rglob("*")):
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            for number, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                code = line.split("//", 1)[0]
                for what, pattern in compiled:
                    if pattern.search(code):
                        found.append(f"{path.relative_to(root)}:{number}: {what} is not on the C++23 feature list")
    return found


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    found = problems(root)
    for line in found:
        print(line, file=sys.stderr)
    print(f"C++23 features: {len(found)} problems (allowed: {', '.join(ALLOWED)})")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
