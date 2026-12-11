"""Tests for the results .db writer."""

import sqlite3
from pathlib import Path
from typing import Any, ClassVar

import pytest

from Database.History import History
from Database.Results import Results


def makeResult(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "Category": "Generic",
        "Id": 1,
        "Class": "Sarcasm",
        "Original": "great job",
        "Explanation": "Sarcasm: feigned praise signals mockery.",
        "Guidance": (
            "Replace great with solid.\n1. Swap the praise\n2. Keep the stance"
        ),
        "Corrected": "Pending",
        "Prediction": "Sarcasm",
        "Probability": 0.9,
        "Fold": 2,
        "Report": "Pending",
        "Judge": None,
        "Ranker": None,
    }
    row.update(overrides)

    return row


class ResultsCases:
    columns: ClassVar[list[str]] = [
        "Category",
        "Id",
        "Class",
        "Original",
        "Explanation",
        "Guidance",
        "Corrected",
        "Prediction",
        "Probability",
        "Fold",
        "Report",
        "Judge",
        "Ranker",
    ]
    query: ClassVar[dict[str, str]] = {
        "History": (
            "SELECT Category, ResultId, Field, Previous "
            "FROM History ORDER BY Id"
        ),
        "LegacySchema": Results.query["Schema"].replace(", Ranker TEXT)", ")"),
        "LegacyInsert": (
            "INSERT INTO Results "
            "(Category, Id, Class, Original, Explanation, Guidance, "
            "Corrected, Prediction, Probability, Fold, Report, Judge) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        ),
        "LegacyTrigger": (
            "CREATE TRIGGER HistoryResultsUpdate AFTER UPDATE ON Results "
            "WHEN OLD.Corrected IS NOT NEW.Corrected BEGIN "
            "INSERT INTO History (Category, ResultId, Field, Previous) "
            "VALUES (OLD.Category, OLD.Id, 'Corrected', OLD.Corrected); END"
        ),
        "Triggers": "SELECT name FROM sqlite_schema WHERE type = 'trigger'",
    }

    def testColumnsAreFixedAndOrdered(self) -> None:
        assert Results.columns == self.columns

    def testCollapseJoinsBlankLinesBeforeNumberedItems(self) -> None:
        text = "intro line\n\n1. first\n\n2. second"

        assert (
            Results(Path("dummy.db")).collapse(text)
            == "intro line\n1. first\n2. second"
        )

    def testCollapseHandlesMultipleNewlines(self) -> None:
        text = "intro\n\n\n\n1. first"

        assert Results(Path("dummy.db")).collapse(text) == "intro\n1. first"

    def testCollapseHandlesCrLf(self) -> None:
        text = "intro\r\n\r\n1. first"

        assert Results(Path("dummy.db")).collapse(text) == "intro\n1. first"

    def testCollapseKeepsSingleNewlines(self) -> None:
        text = "intro\n1. first"

        assert Results(Path("dummy.db")).collapse(text) == text

    def testCollapseKeepsBlankLinesBeforePlainText(self) -> None:
        text = "intro\n\nplain paragraph"

        assert Results(Path("dummy.db")).collapse(text) == text

    def testBuildPreservesColumnOrder(self) -> None:
        row = makeResult()
        tuples = Results(Path("dummy.db")).build([row])

        assert tuples == [tuple(row[column] for column in self.columns)]

    def testBuildCollapsesOnlyGuidance(self) -> None:
        guidance = "text\n\n1. item"
        row = makeResult(Guidance=guidance, Explanation="text\n\n1. item")
        tuples = Results(Path("dummy.db")).build([row])
        guidanceIndex = self.columns.index("Guidance")
        explanationIndex = self.columns.index("Explanation")

        assert tuples[0][guidanceIndex] == "text\n1. item"
        assert tuples[0][explanationIndex] == "text\n\n1. item"

    def testBuildHandlesMultipleRows(self) -> None:
        rows = [makeResult(Id=1), makeResult(Id=2)]

        assert len(Results(Path("dummy.db")).build(rows)) == 2

    def testSaveCreatesSchemaAndRows(self, tmp_path: Path) -> None:
        path = tmp_path / "out" / "results.db"
        report = (
            "Ranker: Review Correction first.\n"
            "Decider: Correction: Restore the intended meaning."
        )

        Results(path).save([makeResult(Report=report)])

        with sqlite3.connect(path) as connection:
            info = connection.execute("PRAGMA table_info(Results)").fetchall()
            names = [column[1] for column in info]
            rows = connection.execute("SELECT * FROM Results").fetchall()
            triggers = connection.execute(self.query["Triggers"]).fetchall()

        assert names == self.columns
        assert len(rows) == 1
        assert rows[0][0] == "Generic"
        assert rows[0][8] == 0.9
        assert rows[0][self.columns.index("Report")] == report
        assert not triggers

    def testSaveCreatesParentDirectories(self, tmp_path: Path) -> None:
        path = tmp_path / "deep" / "nested" / "results.db"

        Results(path).save([makeResult()])

        assert path.is_file()

    @pytest.mark.parametrize("judge", ["Yes", "No", None])
    def testSavePersistsJudge(self, tmp_path: Path, judge: str | None) -> None:
        path = tmp_path / "results.db"
        Results(path).save([makeResult(Judge=judge)])

        with sqlite3.connect(path) as connection:
            stored = connection.execute("SELECT Judge FROM Results").fetchone()

        assert stored == (judge,)

    def testSaveAppendsRows(self, tmp_path: Path) -> None:
        path = tmp_path / "results.db"

        Results(path).save([makeResult(Id=1)])
        Results(path).save([makeResult(Id=2)])

        with sqlite3.connect(path) as connection:
            count = connection.execute(
                "SELECT COUNT(*) FROM Results"
            ).fetchone()[0]

        assert count == 2

    def testSaveCollapsesGuidanceInFile(self, tmp_path: Path) -> None:
        path = tmp_path / "results.db"

        Results(path).save([makeResult(Guidance="text\n\n1. item")])

        with sqlite3.connect(path) as connection:
            row = connection.execute("SELECT Guidance FROM Results").fetchone()

        assert row[0] == "text\n1. item"

    def testUpdateSavesOnlyPreviousValuesForLegacySession(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "legacy.db"
        results = Results(path)
        row = makeResult(Explanation="First.")
        other = makeResult(Category="Hyperbole")

        with sqlite3.connect(path) as connection:
            connection.execute(Results.query["Schema"])
            connection.execute(Results.query["Index"])
            connection.executemany(
                Results.query["Insert"], results.build([row, other])
            )

        results.update("Explainer", row, ("Second.",))
        results.update("Explainer", row, ("Second.",))
        results.update("Decider", row, ("Yes",))
        results.update("Explainer", row, ("Third.",))

        with sqlite3.connect(path) as connection:
            changes = connection.execute(self.query["History"]).fetchall()

        generic, hyperbole = results.load()
        assert generic["Explanation"] == "Third."
        assert generic["Judge"] == "Yes"
        assert hyperbole == other
        assert changes == [
            ("Generic", 1, "Explanation", "First."),
            ("Generic", 1, "Judge", None),
            ("Generic", 1, "Explanation", "Second."),
        ]

    def testRecordKeepsHistoryWithTheUpdate(self, tmp_path: Path) -> None:
        path = tmp_path / "session.db"
        results = Results(path)
        row = makeResult(Report="First report.")
        previous: list[dict[str, Any]] = []
        results.record(row, previous=previous)
        updated = dict(row, Probability=0.7, Report="Second report.")
        results.record(updated, previous=previous, scope="Harness")

        orphan = {
            "Category": "Generic",
            "Id": 2,
            "Location": "Ranker",
            "Reason": "Error",
        }
        failed = dict(updated, Report="Uncommitted report.", Flag=[orphan])

        with pytest.raises(sqlite3.IntegrityError):
            results.record(failed, previous=previous, scope="Harness")

        with sqlite3.connect(path) as connection:
            changes = connection.execute(self.query["History"]).fetchall()

        assert results.load() == [updated]
        assert changes == [
            ("Generic", 1, "Probability", 0.9),
            ("Generic", 1, "Report", "First report."),
        ]

    def testRankerUpgradesLegacySessionAndTracksChanges(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / "legacy.db"
        results = Results(path)
        original = makeResult(
            Corrected="Original correction.", Report="Report."
        )
        columns = self.columns[:-1]

        with sqlite3.connect(path) as connection:
            connection.execute(self.query["LegacySchema"])
            connection.execute(Results.query["Index"])
            connection.execute(History.query["Schema"])
            connection.execute(self.query["LegacyTrigger"])
            connection.execute(
                self.query["LegacyInsert"],
                tuple(original[column] for column in columns),
            )
            connection.execute(
                History.query["Insert"],
                ("Generic", 1, "Report", None, "Earlier report."),
            )

        before = path.read_bytes()
        assert results.load() == [original]
        assert path.read_bytes() == before

        ranking = "Ranker: No problems identified."
        results.update("Ranker", original, (ranking,))
        results.update("Correction", original, (original["Corrected"],))
        assert results.load() == [dict(original, Ranker=ranking)]

        results.update("Correction", original, ("New correction.",))
        with pytest.raises(ValueError, match="Ranker inputs changed"):
            results.update("Ranker", original, (ranking,))

        assert results.load() == [dict(original, Corrected="New correction.")]

        with sqlite3.connect(path) as connection:
            assert not connection.execute(self.query["Triggers"]).fetchall()
            assert connection.execute(self.query["History"]).fetchall() == [
                ("Generic", 1, "Report", "Earlier report."),
                ("Generic", 1, "Ranker", None),
                ("Generic", 1, "Corrected", "Original correction."),
                ("Generic", 1, "Ranker", ranking),
            ]
