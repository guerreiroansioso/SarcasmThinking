"""Tests for the input .db access layer."""

import sqlite3
from pathlib import Path
from typing import ClassVar

import pytest

from Database.Input import Input
from Errors import Errors


class InputCases:
    rows: ClassVar[dict[str, list[tuple[int, str, str]]]] = {
        "Generic": [(1, "Sarcasm", "great job"), (2, "Not sarcasm", "thanks")],
        "Hyperbole": [(3, "Sarcasm", "literally died")],
        "Rhetorical": [(4, "Not sarcasm", "really?")],
    }

    def makeDb(self, path: Path, tables: list[str]) -> Path:
        with sqlite3.connect(path) as connection:
            for table in tables:
                connection.execute(
                    f'CREATE TABLE "{table}" ('
                    "Id INTEGER PRIMARY KEY, "
                    "Class TEXT NOT NULL, "
                    "Text TEXT NOT NULL)"
                )

                for row in self.rows.get(table, []):
                    connection.execute(
                        f'INSERT INTO "{table}" (Id, Class, Text) '
                        "VALUES (?, ?, ?)",
                        row,
                    )

        return path

    def testLoadReturnsAllMatchingTables(self, tmp_path: Path) -> None:
        path = self.makeDb(
            tmp_path / "input.db",
            ["Generic", "Hyperbole", "Rhetorical"],
        )
        rows = Input(path).load()

        assert len(rows) == 4

        categories = [row["Category"] for row in rows]

        assert categories == [
            "Generic",
            "Generic",
            "Hyperbole",
            "Rhetorical",
        ]

    def testLoadMapsTextToOriginal(self, tmp_path: Path) -> None:
        path = self.makeDb(tmp_path / "input.db", ["Generic"])
        rows = Input(path).load()

        assert rows[0]["Original"] == "great job"
        assert rows[0]["Class"] == "Sarcasm"
        assert rows[0]["Id"] == 1
        assert "Text" not in rows[0]

    def testLoadLimitsRowsPerTable(self, tmp_path: Path) -> None:
        path = self.makeDb(
            tmp_path / "input.db",
            ["Generic", "Hyperbole", "Rhetorical"],
        )
        rows = Input(path).load(1)

        assert len(rows) == 3

        for row in rows:
            assert row["Id"] in (1, 3, 4)

    def testLoadLimitNoneReturnsEverything(self, tmp_path: Path) -> None:
        path = self.makeDb(tmp_path / "input.db", ["Generic"])

        assert len(Input(path).load(None)) == 2

    def testLoadSkipsUnknownTables(self, tmp_path: Path) -> None:
        path = self.makeDb(
            tmp_path / "input.db",
            ["Generic", "Unrelated"],
        )
        rows = Input(path).load()

        assert [row["Category"] for row in rows] == ["Generic", "Generic"]

    def testLoadOnlyUnknownTablesFails(self, tmp_path: Path) -> None:
        path = self.makeDb(tmp_path / "input.db", ["Unrelated"])

        with pytest.raises(ValueError) as caught:
            Input(path).load()

        assert "IN001" in str(caught.value)

    def testLoadEmptyDatabaseFails(self, tmp_path: Path) -> None:
        path = tmp_path / "input.db"

        with sqlite3.connect(path):
            pass

        with pytest.raises(ValueError) as caught:
            Input(path).load()

        assert Errors.codes["IN001"] in str(caught.value)

    def testFindPreservesCanonicalOrder(self, tmp_path: Path) -> None:
        path = self.makeDb(
            tmp_path / "input.db",
            ["Rhetorical", "Generic", "Hyperbole"],
        )

        with sqlite3.connect(path) as connection:
            found = Input(path).find(connection)

        assert found == ["Generic", "Hyperbole", "Rhetorical"]

    def testFindReturnsEmptyForNoMatches(self, tmp_path: Path) -> None:
        path = self.makeDb(tmp_path / "input.db", ["Unrelated"])

        with sqlite3.connect(path) as connection:
            assert Input(path).find(connection) == []

    def testAcceptsStringPath(self, tmp_path: Path) -> None:
        path = self.makeDb(tmp_path / "input.db", ["Generic"])

        assert len(Input(str(path)).load()) == 2
