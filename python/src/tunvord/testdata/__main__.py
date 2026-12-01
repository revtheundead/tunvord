"""Write the test fixtures: python -m tunvord.testdata --out tests/fixtures"""

import argparse
import sys
from pathlib import Path

from tunvord.testdata import write_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tunvord.testdata", description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures"))
    args = parser.parse_args(argv)
    for path in write_all(args.out):
        print(f"wrote {path} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
