"""Tests for the global error registry."""

from typing import ClassVar

import pytest
from pydantic_ai import ModelRetry, ToolFailed

from Errors import Errors


class ErrorsCases:
    expected: ClassVar[list[str]] = [
        "IN001",
        "EX002",
        "EX003",
        "EX004",
        "EX005",
        "GU001",
        "GU002",
        "GU003",
        "GU004",
        "CO001",
        "CO002",
        "CO003",
        "CO004",
        "BO001",
        "BO002",
        "BO003",
        "BO004",
        "OP002",
        "OP003",
        "SE001",
        "RA001",
        "RA002",
        "RA003",
        "DE001",
        "AS001",
        "PR001",
        "PR002",
        "PR003",
        "PR004",
        "PT001",
        "TO001",
    ]

    def testCodesCoverExpectedRegistry(self) -> None:
        assert sorted(Errors.codes) == sorted(self.expected)

    def testEveryMessageIsNonEmpty(self) -> None:
        for code, message in Errors.codes.items():
            assert message.strip(), code

    def testFailRaisesValueError(self) -> None:
        with pytest.raises(ValueError) as caught:
            Errors().fail("SE001")

        assert "SE001" in str(caught.value)
        assert Errors.codes["SE001"] in str(caught.value)

    def testFailPrefixesCodeToMessage(self) -> None:
        with pytest.raises(ValueError) as caught:
            Errors().fail("BO001")

        assert str(caught.value).startswith("BO001: ")

    def testFailEveryCodeRaises(self) -> None:
        for code in self.expected:
            with pytest.raises(ValueError) as caught:
                Errors().fail(code)

            assert code in str(caught.value)

    def testFailUnknownCodeRaisesKeyError(self) -> None:
        with pytest.raises(KeyError):
            Errors().fail("ZZ999")

    @pytest.mark.parametrize("error", [ModelRetry, ToolFailed])
    def testNativeAgentErrorsUseSharedRegistry(
        self, error: type[Exception]
    ) -> None:
        with pytest.raises(error, match="RA001"):
            Errors().fail("RA001", error)
