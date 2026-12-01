"""Python tools for the tunvord inference engine.

The package talks to the engine through files and HTTP only. Its base install is numpy and
safetensors; heavier tools live in extras and are imported only by the commands that need them.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("tunvord")
except PackageNotFoundError:  # run from copied source without installing, as in a Modal container
    __version__ = "0+unknown"
__all__ = ["__version__"]
