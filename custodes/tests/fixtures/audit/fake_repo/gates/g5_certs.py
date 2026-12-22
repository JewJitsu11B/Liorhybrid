"""Fake G5: one value corruption per example certificate."""


def value_mutations(cert):
    return [("result:x", dict(cert))]


def structural_mutations(cert):
    return [("stale-sha256", dict(cert))]
