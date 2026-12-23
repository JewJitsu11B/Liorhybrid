# Minimal hand-written stub for tifffile 2026.12.12: only the names tools/imaging/readers.py uses. Its arrays are
# numpy's; the two attributes and two methods used are declared here, so the stub does not need numpy.
from typing import IO

__version__: str

class _DType:
    name: str

class _Array:
    shape: tuple[int, ...]
    dtype: _DType
    def ravel(self) -> _Array: ...
    def tolist(self) -> list[int]: ...

class TiffTag:
    code: int
    dtype: int
    value: object

class TiffPage:
    offset: int
    tags: list[TiffTag]
    def asarray(self) -> _Array: ...

class TiffFile:
    pages: list[TiffPage]
    def __init__(self, file: IO[bytes]) -> None: ...
    def __enter__(self) -> TiffFile: ...
    def __exit__(self, *args: object) -> None: ...
