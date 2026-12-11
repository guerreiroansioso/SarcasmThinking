"""Tests for the in-memory session holder."""

from pathlib import Path

import pytest

from Errors import Errors
from Provider import Name, Provider
from Session import Session


class SessionCases:
    def testGetBeforeSetFails(self) -> None:
        Session.path = None

        with pytest.raises(ValueError) as caught:
            Session().get()

        assert "SE001" in str(caught.value)
        assert Errors.codes["SE001"] in str(caught.value)

    def testSetAndGetRoundTrip(self, tmp_path: Path) -> None:
        path = tmp_path / "session.db"

        Session().set(path)

        assert Session().get() == path

    def testSetAcceptsString(self, tmp_path: Path) -> None:
        path = tmp_path / "session.db"

        Session().set(str(path))

        assert Session().get() == path
        assert isinstance(Session().get(), Path)

    def testSetOverwritesPreviousPath(self, tmp_path: Path) -> None:
        first = tmp_path / "first.db"
        second = tmp_path / "second.db"

        Session().set(first)
        Session().set(second)

        assert Session().get() == second

    def testSharedAcrossInstances(self, tmp_path: Path) -> None:
        path = tmp_path / "session.db"

        Session().set(path)

        assert Session().get() == path

    def testSharesProviderAcrossInstances(self, tmp_path: Path) -> None:
        provider = Provider(model="Custom/Model")
        Session().set(tmp_path / "session.db", provider)

        assert Session().provider is provider

    def testSetResetsProviderToDefault(self, tmp_path: Path) -> None:
        Session().set(tmp_path / "first.db", Provider(model="Custom/Model"))
        Session().set(tmp_path / "second.db")

        assert Session().provider.name == Name.OpenRouter
