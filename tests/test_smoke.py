from __future__ import annotations

from unittest import mock

from enginetailor.smoke import _missing_optional_dependency


def _triton_language_missing() -> ModuleNotFoundError:
    error = ModuleNotFoundError("No module named 'triton.language'")
    error.name = "triton.language"
    return error


def test_smoke_skips_only_declared_missing_dependency_roots() -> None:
    # Pin the absent-root observation; the host may have Triton installed.
    with mock.patch("enginetailor.smoke.importlib.util.find_spec", return_value=None):
        assert _missing_optional_dependency(_triton_language_missing()) == "triton"

        internal = ModuleNotFoundError("No module named 'enginetailor.misspelled'")
        internal.name = "enginetailor.misspelled"
        assert _missing_optional_dependency(internal) is None

        undeclared = ModuleNotFoundError("No module named 'accidental_dependency'")
        undeclared.name = "accidental_dependency"
        assert _missing_optional_dependency(undeclared) is None


def test_smoke_does_not_hide_broken_installed_optional_dependency() -> None:
    assert _missing_optional_dependency(ImportError("missing exported symbol")) is None
    with mock.patch("enginetailor.smoke.importlib.util.find_spec", return_value=object()):
        assert _missing_optional_dependency(_triton_language_missing()) is None


def test_smoke_does_not_hide_unresolvable_optional_dependency_spec() -> None:
    # A broken spec lookup does not prove that the dependency is absent.
    with mock.patch("enginetailor.smoke.importlib.util.find_spec", side_effect=ValueError):
        assert _missing_optional_dependency(_triton_language_missing()) is None
