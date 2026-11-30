"""The base install stays light: importing tunvord loads none of the heavy libraries."""

import subprocess
import sys

HEAVY = ("torch", "transformers", "sklearn")


def test_importing_tunvord_loads_no_heavy_library():
    code = (
        f"import sys, tunvord, tunvord.cli, tunvord.reference;print(','.join(m for m in {HEAVY!r} if m in sys.modules))"
    )
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert loaded == ""
