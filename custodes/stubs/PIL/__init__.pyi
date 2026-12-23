# Minimal hand-written stub for Pillow 13.0.0: only the names tools/imaging/readers.py uses. The decoders are installed
# in the imaging environment only (tools/imaging/requirements-imaging.lock), never where the type checkers run.
from collections.abc import ItemsView
from typing import IO

__version__: str

class TiffImagePlugin:
    """In Pillow a module of its own; its one class that is used here is declared in this place."""
    class ImageFileDirectory_v2:
        next: int
        tagtype: dict[int, int]
        def __init__(self, ifh: bytes = ...) -> None: ...
        def load(self, fp: IO[bytes]) -> None: ...
        def items(self) -> ItemsView[int, object]: ...
