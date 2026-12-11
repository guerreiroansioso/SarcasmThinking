"""Store and read previous session values."""

import sqlite3
from typing import Any, ClassVar


class History:
    query: ClassVar[dict[str, str]] = {
        "Begin": "BEGIN IMMEDIATE",
        "Schema": (
            "CREATE TABLE IF NOT EXISTS History ("
            "Id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "Category TEXT NOT NULL, ResultId INTEGER NOT NULL, "
            "Field TEXT NOT NULL, Location TEXT, Previous, "
            "Timestamp TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
            "FOREIGN KEY (Category, ResultId) "
            "REFERENCES Results (Category, Id) ON UPDATE CASCADE)"
        ),
        "Index": (
            "CREATE INDEX IF NOT EXISTS HistoryResult ON History "
            "(Category, ResultId, Id)"
        ),
        "Exists": (
            "SELECT 1 FROM sqlite_schema "
            "WHERE type = 'table' AND name = 'History'"
        ),
        "AfterReport": (
            "WITH Latest AS ("
            "SELECT Category, ResultId, Field, MAX(Id) AS Revision "
            "FROM History WHERE Location IS NULL "
            "GROUP BY Category, ResultId, Field"
            ") "
            "SELECT Changed.Category, Changed.ResultId, Changed.Field "
            "FROM Latest Changed "
            "LEFT JOIN Latest Report ON Report.Category = Changed.Category "
            "AND Report.ResultId = Changed.ResultId "
            "AND Report.Field = 'Report' "
            "WHERE Changed.Field != 'Report' "
            "AND Changed.Revision > COALESCE(Report.Revision, 0)"
        ),
        "DropResultsTrigger": "DROP TRIGGER IF EXISTS HistoryResultsUpdate",
        "DropFlagUpdateTrigger": "DROP TRIGGER IF EXISTS HistoryFlagUpdate",
        "DropFlagDeleteTrigger": "DROP TRIGGER IF EXISTS HistoryFlagDelete",
        "Insert": (
            "INSERT INTO History "
            "(Category, ResultId, Field, Location, Previous) "
            "VALUES (?, ?, ?, ?, ?)"
        ),
    }

    def prepare(self, connection: sqlite3.Connection) -> None:
        if not connection.in_transaction:
            connection.execute(self.query["Begin"])

        connection.execute(self.query["DropResultsTrigger"])
        connection.execute(self.query["DropFlagUpdateTrigger"])
        connection.execute(self.query["DropFlagDeleteTrigger"])
        connection.execute(self.query["Schema"])
        connection.execute(self.query["Index"])

    def save(
        self,
        connection: sqlite3.Connection,
        category: str,
        rowId: int,
        field: str,
        previous: Any,
        *,
        location: str | None = None,
    ) -> None:
        connection.execute(
            self.query["Insert"], (category, rowId, field, location, previous)
        )

    def find(
        self, connection: sqlite3.Connection
    ) -> dict[tuple[str, int], set[str]]:
        fields: dict[tuple[str, int], set[str]] = {}

        if connection.execute(self.query["Exists"]).fetchone() is None:
            return fields

        for category, rowId, field in connection.execute(
            self.query["AfterReport"]
        ):
            fields.setdefault((category, rowId), set()).add(field)

        return fields
