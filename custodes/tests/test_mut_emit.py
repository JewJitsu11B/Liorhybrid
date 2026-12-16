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
