"""Tests for the Tools usage registry."""

import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import ClassVar

import pytest

from Database.Tools import Tools
from Tools.Coach import Coach
from Tools.Examples import Examples
from Tools.Inspector import Inspector


class ToolsCases:
    query: ClassVar[dict[str, str]] = {
        "Rows": (
            "SELECT Category, Id, Agent, Tool, Timestamp, Error, Input, Output "
            "FROM Tools ORDER BY rowid"
        ),
    }

    def read(self, path: Path) -> list[tuple[object, ...]]:
        with sqlite3.connect(path) as connection:
            return connection.execute(self.query["Rows"]).fetchall()

    def testColumnsArePascalCase(self) -> None:
        assert Tools.columns == [
            "Category",
            "Id",
            "Agent",
            "Tool",
            "Timestamp",
            "Error",
            "Input",
            "Output",
        ]

    def testLogStoresSuccessRow(self, tmp_path: Path) -> None:
        path = tmp_path / "out.db"

        Tools(path).log("Generic", 7, "Explainer", "Coach", None)

        rows = self.read(path)

        assert len(rows) == 1
        category, rowId, agent, tool, stamp, error, input, output = rows[0]
        assert (category, rowId, agent, tool) == (
            "Generic",
            7,
            "Explainer",
            "Coach",
        )
        assert isinstance(stamp, str)
        assert stamp
        assert datetime.fromisoformat(stamp).utcoffset() == timedelta(0)
        assert error is None
        assert input == "No arguments."
        assert output is None

    def testLogStoresFailureRow(self, tmp_path: Path) -> None:
        path = tmp_path / "out.db"

        Tools(path).log("Generic", 7, "Guidance", "Inspector", "boom")

        rows = self.read(path)

        assert rows[0][5] == "boom"

    def testLogAppendsRows(self, tmp_path: Path) -> None:
        path = tmp_path / "out.db"
        tools = Tools(path)

        tools.log("Generic", 7, "Explainer", "Opening", None)
        tools.log("Generic", 7, "Explainer", "Opening", None)

        rows = self.read(path)

        assert len(rows) == 2

    def testTraceReturnsValueAndLogs(self, tmp_path: Path) -> None:
        path = tmp_path / "out.db"

        result = Tools(path).trace(
            "Generic",
            7,
            "Explainer",
            "Examples",
            lambda: "value",
        )

        assert result == "value"

        rows = self.read(path)

        assert len(rows) == 1
        assert rows[0][3] == "Examples"
        assert rows[0][5] is None

    def testTraceLogsFailureAndReraises(self, tmp_path: Path) -> None:
        path = tmp_path / "out.db"

        def explode() -> str:
            raise ValueError("boom")

        with pytest.raises(ValueError):
            Tools(path).trace(
                "Generic",
                7,
                "Guidance",
                "Coach",
                explode,
            )

        rows = self.read(path)

        assert len(rows) == 1
        assert rows[0][5] == "boom"

    def testLogStoresReadableDetails(self, tmp_path: Path) -> None:
        path = tmp_path / "session.db"
        tools = Tools(path)
        input = "Text:  Keep spaces and\nline breaks.  "
        output = tools.render(Inspector().inspect("A delay?"))

        tools.log("Generic", 7, "Correction", "Inspector", None, input, output)

        assert self.read(path)[0][6:] == (input, output)
        assert output == (
            "Words: 2 | Characters: 8 | Lines: 1 | Numbered items: 0\n"
            "Surface elements: QuestionMark: 1."
        )

    def testRendersInspectorWithoutInferringMeaning(
        self, tmp_path: Path
    ) -> None:
        tools = Tools(tmp_path / "session.db")
        inspection = Inspector().inspect("Not now? Really?")

        assert tools.render(inspection) == (
            "Words: 3 | Characters: 16 | Lines: 1 | Numbered items: 0\n"
            "Surface elements: Negation: 1, QuestionMark: 2."
        )
        assert tools.render(Inspector().inspect("Plain words")) == (
            "Words: 2 | Characters: 11 | Lines: 1 | Numbered items: 0\n"
            "Surface elements: None."
        )

    def testRendersCoachAndExamplesReproducibly(self, tmp_path: Path) -> None:
        tools = Tools(tmp_path / "session.db")
        advice = Coach().help("Explainer", "Sarcasm", "Mixed")
        examples = Examples().compose("Mixed", 0)

        assert tools.render(advice) == tools.render(advice)
        assert tools.render(advice).startswith("Steps:\n- ")
        assert "Cautions:\n- " in tools.render(advice)
        assert "Formats: SubjectFirst1Sentence0Action" in tools.render(advice)
        assert tools.render(examples).startswith("1. Sarcasm (")
        assert f"Statement: {examples[0].statement}" in tools.render(examples)
        assert f"Explanation: {examples[0].explanation}" in tools.render(
            examples
        )
        assert f"Guidance: {examples[0].guidance}" in tools.render(examples)
        assert tools.render({"pattern": "Mixed", "variant": 0}) == (
            "Pattern: Mixed\nVariant: 0"
        )
        assert tools.render([True, False, None]) == ("1. Yes\n2. No\n3. None")
