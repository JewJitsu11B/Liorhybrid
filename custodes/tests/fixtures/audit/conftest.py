"""The fake repository under this folder is data for tests/test_audit_fixtures.py, never part of the test suite:
its tests/test_*.py files exist to be counted by the audit's own `pytest --collect-only` (run with the fake
repository as rootdir, where its pytest.ini keeps this conftest out)."""
collect_ignore_glob = ["*"]
