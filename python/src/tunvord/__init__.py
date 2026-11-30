"""Python tools for the tunvord inference engine.

The package talks to the engine through files and HTTP only. Its base install is numpy and
safetensors; heavier tools live in extras and are imported only by the commands that need them.
"""

from importlib.metadata import version

__version__ = version("tunvord")
__all__ = ["__version__"]
