"""Fake G5: one value corruption per example certificate."""


def value_mutations(cert):
    return [("result:x", dict(cert))]
