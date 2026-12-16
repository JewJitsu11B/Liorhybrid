"""Mutation-killing tests for custodes_cert/emit.py and the renderers it drives in specs.py.

The emitter is a fixed template: the Lean text for a certificate is part of the trust story, so any change
to it must be deliberate. GOLDEN pins sha256(source + "\\n" + result name) of every self-test certificate
under every engine and band setting (a refusal pins its exact message). Regenerate only for an intended
template change, and say so in the commit."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))
from custodes_cert import SCHEMA, emit, schema  # noqa: E402

CERTS = Path(emit.__file__).resolve().parent / "selftest_certs"   # next to the module under test

GOLDEN: dict[str, str] = {
    'det_pivot|auto|1': '5cb4e110377eaad833aa292d740e0a107968e5f3d8d48634fcb42909513482fa',
    'det_pivot|auto|2': '5cb4e110377eaad833aa292d740e0a107968e5f3d8d48634fcb42909513482fa',
    'det_pivot|auto|None': '5cb4e110377eaad833aa292d740e0a107968e5f3d8d48634fcb42909513482fa',
    'det_pivot|intlist|1': '5cb4e110377eaad833aa292d740e0a107968e5f3d8d48634fcb42909513482fa',
    'det_pivot|intlist|2': '5cb4e110377eaad833aa292d740e0a107968e5f3d8d48634fcb42909513482fa',
    'det_pivot|intlist|None': '5cb4e110377eaad833aa292d740e0a107968e5f3d8d48634fcb42909513482fa',
    'det_pivot|matrix|1': 'SchemaError: a pivoted Q.det certificate (swaps) needs the intlist engine',
    'det_pivot|matrix|2': 'SchemaError: a pivoted Q.det certificate (swaps) needs the intlist engine',
    'det_pivot|matrix|None': 'SchemaError: a pivoted Q.det certificate (swaps) needs the intlist engine',
    'det|auto|1': '3d90942f371bd4f9b89a4b5a1be70f2b0df5530af307b751e0a51c7b36726b77',
    'det|auto|2': '3d90942f371bd4f9b89a4b5a1be70f2b0df5530af307b751e0a51c7b36726b77',
    'det|auto|None': '3d90942f371bd4f9b89a4b5a1be70f2b0df5530af307b751e0a51c7b36726b77',
    'det|intlist|1': '3d90942f371bd4f9b89a4b5a1be70f2b0df5530af307b751e0a51c7b36726b77',
    'det|intlist|2': '3d90942f371bd4f9b89a4b5a1be70f2b0df5530af307b751e0a51c7b36726b77',
    'det|intlist|None': '3d90942f371bd4f9b89a4b5a1be70f2b0df5530af307b751e0a51c7b36726b77',
    'det|matrix|1': 'c4b71cd4ee911371c8ec5dcb2530a971aedda2566100bd669a67731a4ee0c706',
    'det|matrix|2': '7dcd34da09df2e3db3b828cb034b705052e5e56b5a3ebba8678f792594ee296c',
    'det|matrix|None': '17132283c74046abd3c51bb75b5d7d162ca7ba5f27fef8fd26bd7dace34fbc85',
    'game_correlated|auto|1': '1a60a46a5ea7cde64728f8f8c64a1ecfa0ef13bfa37d80a6a5379399ed5d50e6',
    'game_correlated|auto|2': '1a60a46a5ea7cde64728f8f8c64a1ecfa0ef13bfa37d80a6a5379399ed5d50e6',
    'game_correlated|auto|None': '1a60a46a5ea7cde64728f8f8c64a1ecfa0ef13bfa37d80a6a5379399ed5d50e6',
    'game_correlated|intlist|1': '1a60a46a5ea7cde64728f8f8c64a1ecfa0ef13bfa37d80a6a5379399ed5d50e6',
    'game_correlated|intlist|2': '1a60a46a5ea7cde64728f8f8c64a1ecfa0ef13bfa37d80a6a5379399ed5d50e6',
    'game_correlated|intlist|None': '1a60a46a5ea7cde64728f8f8c64a1ecfa0ef13bfa37d80a6a5379399ed5d50e6',
    'game_correlated|matrix|1': '1a60a46a5ea7cde64728f8f8c64a1ecfa0ef13bfa37d80a6a5379399ed5d50e6',
    'game_correlated|matrix|2': '1a60a46a5ea7cde64728f8f8c64a1ecfa0ef13bfa37d80a6a5379399ed5d50e6',
    'game_correlated|matrix|None': '1a60a46a5ea7cde64728f8f8c64a1ecfa0ef13bfa37d80a6a5379399ed5d50e6',
    'game_dominated|auto|1': '5db9a88f7fb3def5f341b9cb831b48416098f94338f1ef09cb913faa39396b43',
    'game_dominated|auto|2': '5db9a88f7fb3def5f341b9cb831b48416098f94338f1ef09cb913faa39396b43',
    'game_dominated|auto|None': '5db9a88f7fb3def5f341b9cb831b48416098f94338f1ef09cb913faa39396b43',
    'game_dominated|intlist|1': '5db9a88f7fb3def5f341b9cb831b48416098f94338f1ef09cb913faa39396b43',
    'game_dominated|intlist|2': '5db9a88f7fb3def5f341b9cb831b48416098f94338f1ef09cb913faa39396b43',
    'game_dominated|intlist|None': '5db9a88f7fb3def5f341b9cb831b48416098f94338f1ef09cb913faa39396b43',
    'game_dominated|matrix|1': '5db9a88f7fb3def5f341b9cb831b48416098f94338f1ef09cb913faa39396b43',
    'game_dominated|matrix|2': '5db9a88f7fb3def5f341b9cb831b48416098f94338f1ef09cb913faa39396b43',
    'game_dominated|matrix|None': '5db9a88f7fb3def5f341b9cb831b48416098f94338f1ef09cb913faa39396b43',
    'game_eps_nash|auto|1': '2488a60ecb77ef9ac951e03a97270bdc50c3ce509a87c34cca97cf0295dc389c',
    'game_eps_nash|auto|2': '2488a60ecb77ef9ac951e03a97270bdc50c3ce509a87c34cca97cf0295dc389c',
    'game_eps_nash|auto|None': '2488a60ecb77ef9ac951e03a97270bdc50c3ce509a87c34cca97cf0295dc389c',
    'game_eps_nash|intlist|1': '2488a60ecb77ef9ac951e03a97270bdc50c3ce509a87c34cca97cf0295dc389c',
    'game_eps_nash|intlist|2': '2488a60ecb77ef9ac951e03a97270bdc50c3ce509a87c34cca97cf0295dc389c',
    'game_eps_nash|intlist|None': '2488a60ecb77ef9ac951e03a97270bdc50c3ce509a87c34cca97cf0295dc389c',
    'game_eps_nash|matrix|1': '2488a60ecb77ef9ac951e03a97270bdc50c3ce509a87c34cca97cf0295dc389c',
    'game_eps_nash|matrix|2': '2488a60ecb77ef9ac951e03a97270bdc50c3ce509a87c34cca97cf0295dc389c',
    'game_eps_nash|matrix|None': '2488a60ecb77ef9ac951e03a97270bdc50c3ce509a87c34cca97cf0295dc389c',
    'game_interval_abstain|auto|1': 'ecb6a48d10bcd7cffcfd659a019dca2306b1512672242cee660da068f230d19f',
    'game_interval_abstain|auto|2': 'ecb6a48d10bcd7cffcfd659a019dca2306b1512672242cee660da068f230d19f',
    'game_interval_abstain|auto|None': 'ecb6a48d10bcd7cffcfd659a019dca2306b1512672242cee660da068f230d19f',
    'game_interval_abstain|intlist|1': 'ecb6a48d10bcd7cffcfd659a019dca2306b1512672242cee660da068f230d19f',
    'game_interval_abstain|intlist|2': 'ecb6a48d10bcd7cffcfd659a019dca2306b1512672242cee660da068f230d19f',
    'game_interval_abstain|intlist|None': 'ecb6a48d10bcd7cffcfd659a019dca2306b1512672242cee660da068f230d19f',
    'game_interval_abstain|matrix|1': 'ecb6a48d10bcd7cffcfd659a019dca2306b1512672242cee660da068f230d19f',
    'game_interval_abstain|matrix|2': 'ecb6a48d10bcd7cffcfd659a019dca2306b1512672242cee660da068f230d19f',
    'game_interval_abstain|matrix|None': 'ecb6a48d10bcd7cffcfd659a019dca2306b1512672242cee660da068f230d19f',
    'game_interval_accept|auto|1': '51222d58cedff72403fd781fbcaadf047f3c1c1a1c5a49bb8916bfc31045ac34',
    'game_interval_accept|auto|2': '51222d58cedff72403fd781fbcaadf047f3c1c1a1c5a49bb8916bfc31045ac34',
    'game_interval_accept|auto|None': '51222d58cedff72403fd781fbcaadf047f3c1c1a1c5a49bb8916bfc31045ac34',
    'game_interval_accept|intlist|1': '51222d58cedff72403fd781fbcaadf047f3c1c1a1c5a49bb8916bfc31045ac34',
    'game_interval_accept|intlist|2': '51222d58cedff72403fd781fbcaadf047f3c1c1a1c5a49bb8916bfc31045ac34',
    'game_interval_accept|intlist|None': '51222d58cedff72403fd781fbcaadf047f3c1c1a1c5a49bb8916bfc31045ac34',
    'game_interval_accept|matrix|1': '51222d58cedff72403fd781fbcaadf047f3c1c1a1c5a49bb8916bfc31045ac34',
    'game_interval_accept|matrix|2': '51222d58cedff72403fd781fbcaadf047f3c1c1a1c5a49bb8916bfc31045ac34',
    'game_interval_accept|matrix|None': '51222d58cedff72403fd781fbcaadf047f3c1c1a1c5a49bb8916bfc31045ac34',
    'game_interval_reject|auto|1': '0c4f889ba94c5a303364c883e074e6103ff09e420d39632a88df048f2443f3f5',
    'game_interval_reject|auto|2': '0c4f889ba94c5a303364c883e074e6103ff09e420d39632a88df048f2443f3f5',
    'game_interval_reject|auto|None': '0c4f889ba94c5a303364c883e074e6103ff09e420d39632a88df048f2443f3f5',
    'game_interval_reject|intlist|1': '0c4f889ba94c5a303364c883e074e6103ff09e420d39632a88df048f2443f3f5',
    'game_interval_reject|intlist|2': '0c4f889ba94c5a303364c883e074e6103ff09e420d39632a88df048f2443f3f5',
    'game_interval_reject|intlist|None': '0c4f889ba94c5a303364c883e074e6103ff09e420d39632a88df048f2443f3f5',
    'game_interval_reject|matrix|1': '0c4f889ba94c5a303364c883e074e6103ff09e420d39632a88df048f2443f3f5',
    'game_interval_reject|matrix|2': '0c4f889ba94c5a303364c883e074e6103ff09e420d39632a88df048f2443f3f5',
    'game_interval_reject|matrix|None': '0c4f889ba94c5a303364c883e074e6103ff09e420d39632a88df048f2443f3f5',
    'game_mixed_nash|auto|1': '937afe5aa9e65a546b48e3338860a9804cb2bd37ca7a02635f55a94e28276247',
    'game_mixed_nash|auto|2': '937afe5aa9e65a546b48e3338860a9804cb2bd37ca7a02635f55a94e28276247',
    'game_mixed_nash|auto|None': '937afe5aa9e65a546b48e3338860a9804cb2bd37ca7a02635f55a94e28276247',
    'game_mixed_nash|intlist|1': '937afe5aa9e65a546b48e3338860a9804cb2bd37ca7a02635f55a94e28276247',
    'game_mixed_nash|intlist|2': '937afe5aa9e65a546b48e3338860a9804cb2bd37ca7a02635f55a94e28276247',
    'game_mixed_nash|intlist|None': '937afe5aa9e65a546b48e3338860a9804cb2bd37ca7a02635f55a94e28276247',
    'game_mixed_nash|matrix|1': '937afe5aa9e65a546b48e3338860a9804cb2bd37ca7a02635f55a94e28276247',
    'game_mixed_nash|matrix|2': '937afe5aa9e65a546b48e3338860a9804cb2bd37ca7a02635f55a94e28276247',
    'game_mixed_nash|matrix|None': '937afe5aa9e65a546b48e3338860a9804cb2bd37ca7a02635f55a94e28276247',
    'game_no_pure_nash|auto|1': '54d9064a9a87a44045ee8bb732ccc91b78c8401331b54bd8e62f016c40e7f843',
    'game_no_pure_nash|auto|2': '54d9064a9a87a44045ee8bb732ccc91b78c8401331b54bd8e62f016c40e7f843',
    'game_no_pure_nash|auto|None': '54d9064a9a87a44045ee8bb732ccc91b78c8401331b54bd8e62f016c40e7f843',
    'game_no_pure_nash|intlist|1': '54d9064a9a87a44045ee8bb732ccc91b78c8401331b54bd8e62f016c40e7f843',
    'game_no_pure_nash|intlist|2': '54d9064a9a87a44045ee8bb732ccc91b78c8401331b54bd8e62f016c40e7f843',
    'game_no_pure_nash|intlist|None': '54d9064a9a87a44045ee8bb732ccc91b78c8401331b54bd8e62f016c40e7f843',
    'game_no_pure_nash|matrix|1': '54d9064a9a87a44045ee8bb732ccc91b78c8401331b54bd8e62f016c40e7f843',
    'game_no_pure_nash|matrix|2': '54d9064a9a87a44045ee8bb732ccc91b78c8401331b54bd8e62f016c40e7f843',
    'game_no_pure_nash|matrix|None': '54d9064a9a87a44045ee8bb732ccc91b78c8401331b54bd8e62f016c40e7f843',
    'game_not_correlated|auto|1': '9500aa7e206be5d5103904d1556597a3add97c0335fb1db829e3be5a133d058c',
    'game_not_correlated|auto|2': '9500aa7e206be5d5103904d1556597a3add97c0335fb1db829e3be5a133d058c',
    'game_not_correlated|auto|None': '9500aa7e206be5d5103904d1556597a3add97c0335fb1db829e3be5a133d058c',
    'game_not_correlated|intlist|1': '9500aa7e206be5d5103904d1556597a3add97c0335fb1db829e3be5a133d058c',
    'game_not_correlated|intlist|2': '9500aa7e206be5d5103904d1556597a3add97c0335fb1db829e3be5a133d058c',
    'game_not_correlated|intlist|None': '9500aa7e206be5d5103904d1556597a3add97c0335fb1db829e3be5a133d058c',
    'game_not_correlated|matrix|1': '9500aa7e206be5d5103904d1556597a3add97c0335fb1db829e3be5a133d058c',
    'game_not_correlated|matrix|2': '9500aa7e206be5d5103904d1556597a3add97c0335fb1db829e3be5a133d058c',
    'game_not_correlated|matrix|None': '9500aa7e206be5d5103904d1556597a3add97c0335fb1db829e3be5a133d058c',
    'game_pareto_dominated|auto|1': 'c1752d352b021e000e4b54b81d0e2ffb876a6ad3f8bf14d8dd3a120000a23320',
    'game_pareto_dominated|auto|2': 'c1752d352b021e000e4b54b81d0e2ffb876a6ad3f8bf14d8dd3a120000a23320',
    'game_pareto_dominated|auto|None': 'c1752d352b021e000e4b54b81d0e2ffb876a6ad3f8bf14d8dd3a120000a23320',
    'game_pareto_dominated|intlist|1': 'c1752d352b021e000e4b54b81d0e2ffb876a6ad3f8bf14d8dd3a120000a23320',
    'game_pareto_dominated|intlist|2': 'c1752d352b021e000e4b54b81d0e2ffb876a6ad3f8bf14d8dd3a120000a23320',
    'game_pareto_dominated|intlist|None': 'c1752d352b021e000e4b54b81d0e2ffb876a6ad3f8bf14d8dd3a120000a23320',
    'game_pareto_dominated|matrix|1': 'c1752d352b021e000e4b54b81d0e2ffb876a6ad3f8bf14d8dd3a120000a23320',
    'game_pareto_dominated|matrix|2': 'c1752d352b021e000e4b54b81d0e2ffb876a6ad3f8bf14d8dd3a120000a23320',
    'game_pareto_dominated|matrix|None': 'c1752d352b021e000e4b54b81d0e2ffb876a6ad3f8bf14d8dd3a120000a23320',
    'game_pareto_efficient|auto|1': '4aa2da6a2f72e8ccf403bd2ef04a6a337e74a866cebb1b06191e688f495426da',
    'game_pareto_efficient|auto|2': '4aa2da6a2f72e8ccf403bd2ef04a6a337e74a866cebb1b06191e688f495426da',
    'game_pareto_efficient|auto|None': '4aa2da6a2f72e8ccf403bd2ef04a6a337e74a866cebb1b06191e688f495426da',
    'game_pareto_efficient|intlist|1': '4aa2da6a2f72e8ccf403bd2ef04a6a337e74a866cebb1b06191e688f495426da',
    'game_pareto_efficient|intlist|2': '4aa2da6a2f72e8ccf403bd2ef04a6a337e74a866cebb1b06191e688f495426da',
    'game_pareto_efficient|intlist|None': '4aa2da6a2f72e8ccf403bd2ef04a6a337e74a866cebb1b06191e688f495426da',
    'game_pareto_efficient|matrix|1': '4aa2da6a2f72e8ccf403bd2ef04a6a337e74a866cebb1b06191e688f495426da',
    'game_pareto_efficient|matrix|2': '4aa2da6a2f72e8ccf403bd2ef04a6a337e74a866cebb1b06191e688f495426da',
    'game_pareto_efficient|matrix|None': '4aa2da6a2f72e8ccf403bd2ef04a6a337e74a866cebb1b06191e688f495426da',
    'game_pure_nash|auto|1': 'b2182079b9268f8493532cf756cb433344610dc76010d88b5a00ff43d45c694e',
    'game_pure_nash|auto|2': 'b2182079b9268f8493532cf756cb433344610dc76010d88b5a00ff43d45c694e',
    'game_pure_nash|auto|None': 'b2182079b9268f8493532cf756cb433344610dc76010d88b5a00ff43d45c694e',
    'game_pure_nash|intlist|1': 'b2182079b9268f8493532cf756cb433344610dc76010d88b5a00ff43d45c694e',
    'game_pure_nash|intlist|2': 'b2182079b9268f8493532cf756cb433344610dc76010d88b5a00ff43d45c694e',
    'game_pure_nash|intlist|None': 'b2182079b9268f8493532cf756cb433344610dc76010d88b5a00ff43d45c694e',
    'game_pure_nash|matrix|1': 'b2182079b9268f8493532cf756cb433344610dc76010d88b5a00ff43d45c694e',
    'game_pure_nash|matrix|2': 'b2182079b9268f8493532cf756cb433344610dc76010d88b5a00ff43d45c694e',
    'game_pure_nash|matrix|None': 'b2182079b9268f8493532cf756cb433344610dc76010d88b5a00ff43d45c694e',
    'game_undominated|auto|1': '2d613ffb99cc39ee94456779b03fa477b9ece943487cb1ee8e45f137d022a7e1',
    'game_undominated|auto|2': '2d613ffb99cc39ee94456779b03fa477b9ece943487cb1ee8e45f137d022a7e1',
    'game_undominated|auto|None': '2d613ffb99cc39ee94456779b03fa477b9ece943487cb1ee8e45f137d022a7e1',
    'game_undominated|intlist|1': '2d613ffb99cc39ee94456779b03fa477b9ece943487cb1ee8e45f137d022a7e1',
    'game_undominated|intlist|2': '2d613ffb99cc39ee94456779b03fa477b9ece943487cb1ee8e45f137d022a7e1',
    'game_undominated|intlist|None': '2d613ffb99cc39ee94456779b03fa477b9ece943487cb1ee8e45f137d022a7e1',
    'game_undominated|matrix|1': '2d613ffb99cc39ee94456779b03fa477b9ece943487cb1ee8e45f137d022a7e1',
    'game_undominated|matrix|2': '2d613ffb99cc39ee94456779b03fa477b9ece943487cb1ee8e45f137d022a7e1',
    'game_undominated|matrix|None': '2d613ffb99cc39ee94456779b03fa477b9ece943487cb1ee8e45f137d022a7e1',
    'game_zero_sum_value|auto|1': '00132d713d13f6450c18479daf02e10f727d25110340c4a68eaaec33a5574fd4',
    'game_zero_sum_value|auto|2': '00132d713d13f6450c18479daf02e10f727d25110340c4a68eaaec33a5574fd4',
    'game_zero_sum_value|auto|None': '00132d713d13f6450c18479daf02e10f727d25110340c4a68eaaec33a5574fd4',
    'game_zero_sum_value|intlist|1': '00132d713d13f6450c18479daf02e10f727d25110340c4a68eaaec33a5574fd4',
    'game_zero_sum_value|intlist|2': '00132d713d13f6450c18479daf02e10f727d25110340c4a68eaaec33a5574fd4',
    'game_zero_sum_value|intlist|None': '00132d713d13f6450c18479daf02e10f727d25110340c4a68eaaec33a5574fd4',
    'game_zero_sum_value|matrix|1': '00132d713d13f6450c18479daf02e10f727d25110340c4a68eaaec33a5574fd4',
    'game_zero_sum_value|matrix|2': '00132d713d13f6450c18479daf02e10f727d25110340c4a68eaaec33a5574fd4',
    'game_zero_sum_value|matrix|None': '00132d713d13f6450c18479daf02e10f727d25110340c4a68eaaec33a5574fd4',
    'inverse|auto|1': '0922f7c5e0e54ef71b700723e30260e92f3c062bf1a428e7d19a7680e1618e0f',
    'inverse|auto|2': '0922f7c5e0e54ef71b700723e30260e92f3c062bf1a428e7d19a7680e1618e0f',
    'inverse|auto|None': '0922f7c5e0e54ef71b700723e30260e92f3c062bf1a428e7d19a7680e1618e0f',
    'inverse|intlist|1': '0922f7c5e0e54ef71b700723e30260e92f3c062bf1a428e7d19a7680e1618e0f',
    'inverse|intlist|2': '0922f7c5e0e54ef71b700723e30260e92f3c062bf1a428e7d19a7680e1618e0f',
    'inverse|intlist|None': '0922f7c5e0e54ef71b700723e30260e92f3c062bf1a428e7d19a7680e1618e0f',
    'inverse|matrix|1': '9afe9ea10ac7c226af2947276e61659110cfdb1d6ee781f83a937b35598c105c',
    'inverse|matrix|2': 'e5bd4e20fb79ab8a721b07f3ac6cc4dc670b5393f658ef887088d68a58ff1477',
    'inverse|matrix|None': 'd7361c8d0f1a6dcc0a02b24d0beeab233e1beb140fc4fb6dd80ffd66de4b564f',
    'lp_infeasible|auto|1': '31baee41c320bb5a51c1aa94425a26d030c9b5e55e12090beb12dac41b4c883a',
    'lp_infeasible|auto|2': '31baee41c320bb5a51c1aa94425a26d030c9b5e55e12090beb12dac41b4c883a',
    'lp_infeasible|auto|None': '31baee41c320bb5a51c1aa94425a26d030c9b5e55e12090beb12dac41b4c883a',
    'lp_infeasible|intlist|1': '31baee41c320bb5a51c1aa94425a26d030c9b5e55e12090beb12dac41b4c883a',
    'lp_infeasible|intlist|2': '31baee41c320bb5a51c1aa94425a26d030c9b5e55e12090beb12dac41b4c883a',
    'lp_infeasible|intlist|None': '31baee41c320bb5a51c1aa94425a26d030c9b5e55e12090beb12dac41b4c883a',
    'lp_infeasible|matrix|1': '31baee41c320bb5a51c1aa94425a26d030c9b5e55e12090beb12dac41b4c883a',
    'lp_infeasible|matrix|2': '31baee41c320bb5a51c1aa94425a26d030c9b5e55e12090beb12dac41b4c883a',
    'lp_infeasible|matrix|None': '31baee41c320bb5a51c1aa94425a26d030c9b5e55e12090beb12dac41b4c883a',
    'lp_optimal|auto|1': 'dee67d8c39786e2b8094d854d6889bb817e5a57e5adb079b0ee8c6c58339870b',
    'lp_optimal|auto|2': 'dee67d8c39786e2b8094d854d6889bb817e5a57e5adb079b0ee8c6c58339870b',
    'lp_optimal|auto|None': 'dee67d8c39786e2b8094d854d6889bb817e5a57e5adb079b0ee8c6c58339870b',
    'lp_optimal|intlist|1': 'dee67d8c39786e2b8094d854d6889bb817e5a57e5adb079b0ee8c6c58339870b',
    'lp_optimal|intlist|2': 'dee67d8c39786e2b8094d854d6889bb817e5a57e5adb079b0ee8c6c58339870b',
    'lp_optimal|intlist|None': 'dee67d8c39786e2b8094d854d6889bb817e5a57e5adb079b0ee8c6c58339870b',
    'lp_optimal|matrix|1': 'dee67d8c39786e2b8094d854d6889bb817e5a57e5adb079b0ee8c6c58339870b',
    'lp_optimal|matrix|2': 'dee67d8c39786e2b8094d854d6889bb817e5a57e5adb079b0ee8c6c58339870b',
    'lp_optimal|matrix|None': 'dee67d8c39786e2b8094d854d6889bb817e5a57e5adb079b0ee8c6c58339870b',
    'lp_unbounded|auto|1': '9f25178d7e2d19c1cf125d452450c300a955c88686bcbe6924928d9444e5dab4',
    'lp_unbounded|auto|2': '9f25178d7e2d19c1cf125d452450c300a955c88686bcbe6924928d9444e5dab4',
    'lp_unbounded|auto|None': '9f25178d7e2d19c1cf125d452450c300a955c88686bcbe6924928d9444e5dab4',
    'lp_unbounded|intlist|1': '9f25178d7e2d19c1cf125d452450c300a955c88686bcbe6924928d9444e5dab4',
    'lp_unbounded|intlist|2': '9f25178d7e2d19c1cf125d452450c300a955c88686bcbe6924928d9444e5dab4',
    'lp_unbounded|intlist|None': '9f25178d7e2d19c1cf125d452450c300a955c88686bcbe6924928d9444e5dab4',
    'lp_unbounded|matrix|1': '9f25178d7e2d19c1cf125d452450c300a955c88686bcbe6924928d9444e5dab4',
    'lp_unbounded|matrix|2': '9f25178d7e2d19c1cf125d452450c300a955c88686bcbe6924928d9444e5dab4',
    'lp_unbounded|matrix|None': '9f25178d7e2d19c1cf125d452450c300a955c88686bcbe6924928d9444e5dab4',
    'monoid_z4|auto|1': 'de1a5dd7ad38d2ec1cf8a049e2034fe94916b7e028ae8494ddb365f428706340',
    'monoid_z4|auto|2': 'de1a5dd7ad38d2ec1cf8a049e2034fe94916b7e028ae8494ddb365f428706340',
    'monoid_z4|auto|None': 'de1a5dd7ad38d2ec1cf8a049e2034fe94916b7e028ae8494ddb365f428706340',
    'monoid_z4|intlist|1': 'de1a5dd7ad38d2ec1cf8a049e2034fe94916b7e028ae8494ddb365f428706340',
    'monoid_z4|intlist|2': 'de1a5dd7ad38d2ec1cf8a049e2034fe94916b7e028ae8494ddb365f428706340',
    'monoid_z4|intlist|None': 'de1a5dd7ad38d2ec1cf8a049e2034fe94916b7e028ae8494ddb365f428706340',
    'monoid_z4|matrix|1': 'de1a5dd7ad38d2ec1cf8a049e2034fe94916b7e028ae8494ddb365f428706340',
    'monoid_z4|matrix|2': 'de1a5dd7ad38d2ec1cf8a049e2034fe94916b7e028ae8494ddb365f428706340',
    'monoid_z4|matrix|None': 'de1a5dd7ad38d2ec1cf8a049e2034fe94916b7e028ae8494ddb365f428706340',
    'nullity_hodge|auto|1': '0edaeea083fa4a7c4e0c701f812b7788cf267a5d8da24d39d4457eb6a16f13dc',
    'nullity_hodge|auto|2': '0edaeea083fa4a7c4e0c701f812b7788cf267a5d8da24d39d4457eb6a16f13dc',
    'nullity_hodge|auto|None': '0edaeea083fa4a7c4e0c701f812b7788cf267a5d8da24d39d4457eb6a16f13dc',
    'nullity_hodge|intlist|1': '0edaeea083fa4a7c4e0c701f812b7788cf267a5d8da24d39d4457eb6a16f13dc',
    'nullity_hodge|intlist|2': '0edaeea083fa4a7c4e0c701f812b7788cf267a5d8da24d39d4457eb6a16f13dc',
    'nullity_hodge|intlist|None': '0edaeea083fa4a7c4e0c701f812b7788cf267a5d8da24d39d4457eb6a16f13dc',
    'nullity_hodge|matrix|1': '0edaeea083fa4a7c4e0c701f812b7788cf267a5d8da24d39d4457eb6a16f13dc',
    'nullity_hodge|matrix|2': '0edaeea083fa4a7c4e0c701f812b7788cf267a5d8da24d39d4457eb6a16f13dc',
    'nullity_hodge|matrix|None': '0edaeea083fa4a7c4e0c701f812b7788cf267a5d8da24d39d4457eb6a16f13dc',
    'posdef_qi|auto|1': '199a4f1cce2d5ac3fdf0c32f6da4c587baf93f66db7c761645aa04ea3e905bf1',
    'posdef_qi|auto|2': '199a4f1cce2d5ac3fdf0c32f6da4c587baf93f66db7c761645aa04ea3e905bf1',
    'posdef_qi|auto|None': '199a4f1cce2d5ac3fdf0c32f6da4c587baf93f66db7c761645aa04ea3e905bf1',
    'posdef_qi|intlist|1': '199a4f1cce2d5ac3fdf0c32f6da4c587baf93f66db7c761645aa04ea3e905bf1',
    'posdef_qi|intlist|2': '199a4f1cce2d5ac3fdf0c32f6da4c587baf93f66db7c761645aa04ea3e905bf1',
    'posdef_qi|intlist|None': '199a4f1cce2d5ac3fdf0c32f6da4c587baf93f66db7c761645aa04ea3e905bf1',
    'posdef_qi|matrix|1': '199a4f1cce2d5ac3fdf0c32f6da4c587baf93f66db7c761645aa04ea3e905bf1',
    'posdef_qi|matrix|2': '199a4f1cce2d5ac3fdf0c32f6da4c587baf93f66db7c761645aa04ea3e905bf1',
    'posdef_qi|matrix|None': '199a4f1cce2d5ac3fdf0c32f6da4c587baf93f66db7c761645aa04ea3e905bf1',
    'posdef|auto|1': '57dc87c6193fc6ab0106ba905ba81da5a427b67b49c87483e47d7089669693fb',
    'posdef|auto|2': '57dc87c6193fc6ab0106ba905ba81da5a427b67b49c87483e47d7089669693fb',
    'posdef|auto|None': '57dc87c6193fc6ab0106ba905ba81da5a427b67b49c87483e47d7089669693fb',
    'posdef|intlist|1': '57dc87c6193fc6ab0106ba905ba81da5a427b67b49c87483e47d7089669693fb',
    'posdef|intlist|2': '57dc87c6193fc6ab0106ba905ba81da5a427b67b49c87483e47d7089669693fb',
    'posdef|intlist|None': '57dc87c6193fc6ab0106ba905ba81da5a427b67b49c87483e47d7089669693fb',
    'posdef|matrix|1': '57dc87c6193fc6ab0106ba905ba81da5a427b67b49c87483e47d7089669693fb',
    'posdef|matrix|2': '57dc87c6193fc6ab0106ba905ba81da5a427b67b49c87483e47d7089669693fb',
    'posdef|matrix|None': '57dc87c6193fc6ab0106ba905ba81da5a427b67b49c87483e47d7089669693fb',
    'singular|auto|1': '48ffdb159950d1f09c8b5a9027e0b487d00e40a43f99d4b3d849eef19c269f6d',
    'singular|auto|2': '48ffdb159950d1f09c8b5a9027e0b487d00e40a43f99d4b3d849eef19c269f6d',
    'singular|auto|None': '48ffdb159950d1f09c8b5a9027e0b487d00e40a43f99d4b3d849eef19c269f6d',
    'singular|intlist|1': '48ffdb159950d1f09c8b5a9027e0b487d00e40a43f99d4b3d849eef19c269f6d',
    'singular|intlist|2': '48ffdb159950d1f09c8b5a9027e0b487d00e40a43f99d4b3d849eef19c269f6d',
    'singular|intlist|None': '48ffdb159950d1f09c8b5a9027e0b487d00e40a43f99d4b3d849eef19c269f6d',
    'singular|matrix|1': 'a102f29ea162513d6261f682d761e8dcd2aa43205703a67f41f1c35936269d3f',
    'singular|matrix|2': 'a102f29ea162513d6261f682d761e8dcd2aa43205703a67f41f1c35936269d3f',
    'singular|matrix|None': 'a102f29ea162513d6261f682d761e8dcd2aa43205703a67f41f1c35936269d3f',
    'spin_boost|auto|1': 'ff4c328374cbf4123ee7a1ce715b856a67136a7da1ed4ecc5893e2096efa2641',
    'spin_boost|auto|2': 'ff4c328374cbf4123ee7a1ce715b856a67136a7da1ed4ecc5893e2096efa2641',
    'spin_boost|auto|None': 'ff4c328374cbf4123ee7a1ce715b856a67136a7da1ed4ecc5893e2096efa2641',
    'spin_boost|intlist|1': 'ff4c328374cbf4123ee7a1ce715b856a67136a7da1ed4ecc5893e2096efa2641',
    'spin_boost|intlist|2': 'ff4c328374cbf4123ee7a1ce715b856a67136a7da1ed4ecc5893e2096efa2641',
    'spin_boost|intlist|None': 'ff4c328374cbf4123ee7a1ce715b856a67136a7da1ed4ecc5893e2096efa2641',
    'spin_boost|matrix|1': 'ff4c328374cbf4123ee7a1ce715b856a67136a7da1ed4ecc5893e2096efa2641',
    'spin_boost|matrix|2': 'ff4c328374cbf4123ee7a1ce715b856a67136a7da1ed4ecc5893e2096efa2641',
    'spin_boost|matrix|None': 'ff4c328374cbf4123ee7a1ce715b856a67136a7da1ed4ecc5893e2096efa2641',
    'unique_solve|auto|1': '4b3404c1f8a4ac08eacb6e27ff68f09cbb8fd97d3933f9a74f96b8fba8a33a82',
    'unique_solve|auto|2': '4b3404c1f8a4ac08eacb6e27ff68f09cbb8fd97d3933f9a74f96b8fba8a33a82',
    'unique_solve|auto|None': '4b3404c1f8a4ac08eacb6e27ff68f09cbb8fd97d3933f9a74f96b8fba8a33a82',
    'unique_solve|intlist|1': '4b3404c1f8a4ac08eacb6e27ff68f09cbb8fd97d3933f9a74f96b8fba8a33a82',
    'unique_solve|intlist|2': '4b3404c1f8a4ac08eacb6e27ff68f09cbb8fd97d3933f9a74f96b8fba8a33a82',
    'unique_solve|intlist|None': '4b3404c1f8a4ac08eacb6e27ff68f09cbb8fd97d3933f9a74f96b8fba8a33a82',
    'unique_solve|matrix|1': 'fba1a1a1b11334e98ec765f777f4ace5a78f6845c109d0f4ec296038ac653571',
    'unique_solve|matrix|2': 'f71e6dd8a454e01c9ae0213796f7a227163bee0ea0ba61c5a2148a29dfcc5666',
    'unique_solve|matrix|None': '61a9ca481e42e7f415007d07bb53749c2e4f609b01f6bb97d412300aacfc2b93',
    'unitary|auto|1': 'c3c882dd2a2f05f70a4fa9a109b42f69a41b3455988d107e0517309215d60d2c',
    'unitary|auto|2': 'c3c882dd2a2f05f70a4fa9a109b42f69a41b3455988d107e0517309215d60d2c',
    'unitary|auto|None': 'c3c882dd2a2f05f70a4fa9a109b42f69a41b3455988d107e0517309215d60d2c',
    'unitary|intlist|1': 'c3c882dd2a2f05f70a4fa9a109b42f69a41b3455988d107e0517309215d60d2c',
    'unitary|intlist|2': 'c3c882dd2a2f05f70a4fa9a109b42f69a41b3455988d107e0517309215d60d2c',
    'unitary|intlist|None': 'c3c882dd2a2f05f70a4fa9a109b42f69a41b3455988d107e0517309215d60d2c',
    'unitary|matrix|1': 'c3c882dd2a2f05f70a4fa9a109b42f69a41b3455988d107e0517309215d60d2c',
    'unitary|matrix|2': 'c3c882dd2a2f05f70a4fa9a109b42f69a41b3455988d107e0517309215d60d2c',
    'unitary|matrix|None': 'c3c882dd2a2f05f70a4fa9a109b42f69a41b3455988d107e0517309215d60d2c',
}


def load(stem: str) -> dict[str, object]:
    c = json.loads((CERTS / f"{stem}.json").read_text(encoding="utf-8"))
    assert schema.is_obj(c)
    return {str(k): v for k, v in c.items()}


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_emit_golden(key: str) -> None:
    stem, engine, band_s = key.split("|")
    band = None if band_s == "None" else int(band_s)
    try:
        src, name = emit.emit(load(stem), band, engine)
        got = hashlib.sha256((src + "\n" + name).encode()).hexdigest()
    except schema.SchemaError as e:
        got = "SchemaError: " + str(e)
    assert got == GOLDEN[key]


def test_golden_covers_every_selftest_cert() -> None:
    stems = {p.stem for p in CERTS.glob("*.json")}
    assert {k.split("|")[0] for k in GOLDEN} == stems


def test_emit_header_and_name() -> None:
    c = load("inverse")
    src, name = emit.emit(c)
    short = str(c["sha256"])[:16]
    assert name == f"CustodesRun.C{short}.result"
    assert src.startswith("import Custodes\n\n/-! GENERATED by custodes_cert.emit")
    assert f"schema {SCHEMA} · spec {c['spec_id']} · sha256 {c['sha256']} -/" in src
    assert f"namespace CustodesRun.C{short}\n" in src
    assert src.endswith(f"\nend CustodesRun.C{short}\n")
    assert emit.emit(c, None, "auto") == emit.emit(c)


def test_emit_refuses_field_mismatch() -> None:
    c = load("inverse")
    data = c["data"]
    assert c["field"] == "Q" and schema.is_obj(data)
    bad = schema.make(str(c["spec_id"]), "QI", {str(k): v for k, v in data.items()})
    with pytest.raises(schema.SchemaError, match=r"^field 'QI' does not match spec Q\.inverse$"):
        emit.emit(bad)


def test_emit_validates_first() -> None:
    with pytest.raises(schema.SchemaError, match="^certificate is not an object$"):
        emit.emit([])
