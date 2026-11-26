"""ComfyUI-Maxine-Upscaler package entry point.

Importing the package is side-effect free: no DLL is loaded and no VRAM or GPU
memory is reserved. The Maxine runtime is opened on the first node execution.
"""

from __future__ import annotations

if __package__:
    from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS
else:  # Allows running the modules directly for tests.
    from nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # type: ignore[no-redef]

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
