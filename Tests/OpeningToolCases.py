"""Tests for the opening reservation tool."""

from pathlib import Path

import pytest

from Errors import Errors
from Tools.Opening import Opening


class OpeningToolCases:
    def make(self, tmp_path: Path) -> Opening:
        tool = Opening(tmp_path / "session.db", "Explainer")

        tool.create()

        return tool

    def testCheckRecordsValidOpening(self, tmp_path: Path) -> None:
        tool = self.make(tmp_path)

        result = tool.check("red blue green")

        assert result == "Opening recorded: red blue green"
        assert tool.database.read() == ["red blue green"]

    def testCheckRejectsTooFewWords(self, tmp_path: Path) -> None:
        tool = self.make(tmp_path)

        result = tool.check("red blue")

        assert "not valid" in result
        assert tool.database.read() == []

    def testCheckRejectsTooManyWords(self, tmp_path: Path) -> None:
        tool = self.make(tmp_path)

        result = tool.check("red blue green yellow")

        assert "not valid" in result

    def testCheckRejectsCollapsedWhitespace(self, tmp_path: Path) -> None:
        tool = self.make(tmp_path)

        result = tool.check("red  blue green")

        assert "not valid" in result

    def testCheckRejectsLeadingSpace(self, tmp_path: Path) -> None:
        tool = self.make(tmp_path)

        result = tool.check(" red blue green")

        assert "not valid" in result

    def testCheckRejectsEmpty(self, tmp_path: Path) -> None:
        tool = self.make(tmp_path)

        assert "not valid" in tool.check("")

    def testCheckRejectsRecentDuplicate(self, tmp_path: Path) -> None:
        tool = self.make(tmp_path)

        tool.check("red blue green")
        result = tool.check("red blue green")

        assert "already used" in result
        assert "- red blue green" in result
        assert tool.database.read() == ["red blue green"]

    def testCheckAllowsDifferentOpeningAfterDuplicate(
        self, tmp_path: Path
    ) -> None:
        tool = self.make(tmp_path)

        tool.check("red blue green")
        result = tool.check("green red blue")

        assert result == "Opening recorded: green red blue"

    def testValidateRaisesOp002(self, tmp_path: Path) -> None:
        tool = self.make(tmp_path)

        with pytest.raises(ValueError) as caught:
            tool.validate("red blue")

        assert "OP002" in str(caught.value)
        assert Errors.codes["OP002"] in str(caught.value)

    def testValidateAcceptsExactlyThreeWords(self, tmp_path: Path) -> None:
        tool = self.make(tmp_path)

        tool.validate("red blue green")

    def testLastAndLatestProxy(self, tmp_path: Path) -> None:
        tool = self.make(tmp_path)

        assert tool.last() == 0
        assert tool.latest() is None

        tool.check("red blue green")

        assert tool.last() == 1
        assert tool.latest() == "red blue green"
