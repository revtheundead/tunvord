"""One VERSION file feeds CMake and the Python package."""

import subprocess
import sys
from pathlib import Path

import tunvord

ROOT = Path(__file__).resolve().parents[2]


def test_the_package_version_is_the_version_file():
    assert tunvord.__version__ == (ROOT / "VERSION").read_text().strip()


def test_tunvord_lab_prints_its_version():
    done = subprocess.run(
        [sys.executable, "-m", "tunvord.cli", "--version"], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == f"tunvord-lab {tunvord.__version__}"
