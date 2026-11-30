"""The tunvord-lab command. Its subcommands arrive with the milestones that need them."""

import argparse
import sys

from tunvord import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="tunvord-lab",
        description="Python tools for tunvord: capture, probes, calibration and reports.",
        epilog="Example: tunvord-lab --version",
    )
    parser.add_argument("--version", action="version", version=f"tunvord-lab {__version__}")
    parser.parse_args(argv)
    parser.print_help(sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
