"""Tests for the Flag failure registry."""

import sqlite3
from pathlib import Path
from typing import Any, ClassVar

import pytest

from Database.Flag import Flag
from Database.Results import Results


class FlagCases:
    row: ClassVar[dict[str, Any]] = {
        "Category": "Generic",
        "Id": 7,
        "Class": "Sarcasm",
        "Original": "great job",
        "Explanation": "e",
        "Guidance": "g",
        "Corrected": "Pending",
        "Prediction": "Sarcasm",
        "Probability": 0.8,
        "Fold": 1,
        "Report": "Pending",
        "Judge": None,
    }
    flag: ClassVar[dict[str, Any]] = {
        "Category": "Generic",
        "Id": 7,
        "Location": "Guidance",
        "Reason": "guidance exploded",
    }
    query: ClassVar[dict[str, str]] = {
        "History": (
            "SELECT Category, ResultId, Field, Location, Previous "
            "FROM History ORDER BY Id"
        ),
        "LegacyUpdate": (
            "CREATE TRIGGER HistoryFlagUpdate AFTER UPDATE OF Reason ON Flag "
            "BEGIN INSERT INTO History "
            "(Category, ResultId, Field, Location, Previous) "
            "VALUES (OLD.Category, OLD.Id, 'Reason', OLD.Location, OLD.Reason);"
            " END"
        ),
        "LegacyDelete": (
            "CREATE TRIGGER HistoryFlagDelete AFTER DELETE ON Flag "
            "BEGIN INSERT INTO History "
            "(Category, ResultId, Field, Location, Previous) "
            "VALUES (OLD.Category, OLD.Id, 'Reason', OLD.Location, OLD.Reason);"
            " END"
        ),
        "Triggers": "SELECT name FROM sqlite_schema WHERE type = 'trigger'",
    }

    def testColumnsArePascalCase(self) -> None:
        assert Flag.columns == ["Category", "Id", "Location", "Reason"]

    def testSaveCreatesTableAndRoundtrips(self, tmp_path: Path) -> None:
        path = tmp_path / "out.db"
        Results(path).save([dict(self.row)])

        Flag(path).save([dict(self.flag)])

        with sqlite3.connect(path) as connection:
            stored = connection.execute(
                "SELECT Category, Id, Location, Reason FROM Flag"
            ).fetchall()

        assert stored == [
            (
                "Generic",
                7,
                "Guidance",
                "guidance exploded",
            )
        ]

    def testSaveSupportsMultipleFlagsPerRow(self, tmp_path: Path) -> None:
        path = tmp_path / "out.db"
        Results(path).save([dict(self.row)])
        other = dict(self.flag, Location="Boost", Reason="boom")

        Flag(path).save([dict(self.flag), other])

        with sqlite3.connect(path) as connection:
            locations = connection.execute(
                "SELECT Location FROM Flag ORDER BY Location"
            ).fetchall()

        assert locations == [("Boost",), ("Guidance",)]

    def testSaveRejectsOrphanFlags(self, tmp_path: Path) -> None:
        path = tmp_path / "out.db"

        with sqlite3.connect(path) as connection:
            connection.execute(Results.query["Schema"])
            connection.execute(Results.query["Index"])

        with pytest.raises(sqlite3.IntegrityError):
            Flag(path).save([dict(self.flag)])

    def testSaveWithoutFlagsDoesNotCreateFile(self, tmp_path: Path) -> None:
        path = tmp_path / "missing" / "out.db"

        Flag(path).save([])

        assert not path.exists()

    def testHistoryKeepsReplacedAndClearedReasons(self, tmp_path: Path) -> None:
        path = tmp_path / "out.db"
        Results(path).save([dict(self.row)])
        flags = Flag(path)
        flags.save([dict(self.flag)])

        with sqlite3.connect(path) as connection:
            connection.execute(self.query["LegacyUpdate"])
            connection.execute(self.query["LegacyDelete"])

        flags.save([dict(self.flag)])
        flags.save([dict(self.flag, Reason="New failure.")])
        flags.clear("Generic", 7, "Guidance")
        flags.clear("Generic", 7, "Guidance")

        with sqlite3.connect(path) as connection:
            changes = connection.execute(self.query["History"]).fetchall()
            assert not connection.execute(self.query["Triggers"]).fetchall()

        assert not flags.find(self.row)
        assert changes == [
            ("Generic", 7, "Reason", "Guidance", self.flag["Reason"]),
            ("Generic", 7, "Reason", "Guidance", "New failure."),
        ]
