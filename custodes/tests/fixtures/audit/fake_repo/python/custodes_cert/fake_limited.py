"""Fake family spec module, named in [limit]: listed as a stated limit, no gap."""
from typing import Generic, TypeVar

T = TypeVar("T")


class TypedSpec(Generic[T]):
    pass


class Limited(TypedSpec[int]):
    pass
