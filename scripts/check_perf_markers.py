"""Every C++ file with SIMD intrinsics carries a PERF marker and has a scalar reference test.

    python3 scripts/check_perf_markers.py [ROOT]

Complex code is allowed only where a measurement demands it. So a file that uses SIMD
intrinsics must carry a line `// PERF(results/<page>.md): <kernel>`, the results page must
exist, and some test under tests/ must name the kernel together with `ScalarReference`, the
test that holds the SIMD kernel bit-identical to its scalar reference. Exits 1 on any gap.
"""

import re
import sys
from pathlib import Path

INTRINSICS = re.compile(
    r"#\s*include\s*<(?:immintrin|x86intrin|emmintrin|arm_neon|arm_sve)\.h>|\b_mm(?:256|512)?_\w+\(|\bv\w+q_[a-z]\d+\("
)
MARKER = re.compile(r"//\s*PERF\((results/[\w./-]+\.md)\):\s*(\w+)")
SOURCES = ("*.cpp", "*.hpp", "*.cc", "*.h")


def problems(root: Path) -> list[str]:
    found: list[str] = []
    tests = [p.read_text(errors="replace") for p in (root / "tests").rglob("*") if p.suffix in {".cpp", ".hpp"}]
    for pattern in SOURCES:
        for path in sorted((root / "src").rglob(pattern)):
            text = path.read_text(errors="replace")
            if not INTRINSICS.search(text):
                continue
            rel = path.relative_to(root)
            markers = MARKER.findall(text)
            if not markers:
                found.append(f"{rel}: SIMD intrinsics without a // PERF(results/<page>.md): <kernel> marker")
            for page, kernel in markers:
                if not (root / page).is_file():
                    found.append(f"{rel}: PERF marker cites {page}, which doesn't exist")
                if not any(kernel in t and "ScalarReference" in t for t in tests):
                    found.append(f"{rel}: no ScalarReference test under tests/ names kernel {kernel}")
    return found


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    found = problems(root)
    for line in found:
        print(line, file=sys.stderr)
    print(f"PERF markers: {len(found)} problems")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
