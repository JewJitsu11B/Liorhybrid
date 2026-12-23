"""Fake family spec module, neither measured nor named in [limit]: a gap."""
from custodes_cert.fake_limited import TypedSpec


class Unlisted(TypedSpec[int]):
    pass
