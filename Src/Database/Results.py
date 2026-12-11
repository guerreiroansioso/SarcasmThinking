"""Results .db access (SQLite files in Out/, fixed schema per AGENTS.md)."""

import re
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

from Database.Flag import Flag
from Database.History import History
from Errors import Errors


class Results:
    tableName: ClassVar[str] = "Results"
    pattern: ClassVar[re.Pattern[str]] = re.compile(r"(?:\r?\n){2,}(?=\d+\.)")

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
    drafts: ClassVar[dict[str, str]] = {
        "Explainer": "Explanation",
        "Guidance": "Guidance",
        "Correction": "Corrected",
    }
    updates: ClassVar[dict[str, list[str]]] = {
        "Harness": [
            "Explanation",
            "Guidance",
            "Corrected",
            "Prediction",
            "Probability",
            "Fold",
            "Ranker",
            "Report",
            "Judge",
        ],
        "Decider": ["Judge", "Report"],
    }

    query: ClassVar[dict[str, str]] = {
        "Schema": (
            f"CREATE TABLE IF NOT EXISTS {tableName} ("
            "Category TEXT NOT NULL, "
            "Id INTEGER, "
            "Class TEXT, "
            "Original TEXT, "
            "Explanation TEXT, "
            "Guidance TEXT, "
            "Corrected TEXT, "
            "Prediction TEXT, "
            "Probability REAL, "
            "Fold INTEGER, "
            "Report TEXT, "
            "Judge TEXT CHECK (Judge = 'Yes' OR Judge = 'No'), "
            "Ranker TEXT)"
        ),
        "Index": (
            f"CREATE UNIQUE INDEX IF NOT EXISTS ResultsCategoryId ON "
            f"{tableName} (Category, Id)"
        ),
        "Insert": (
            f"INSERT INTO {tableName} ({', '.join(columns)})"
            f" VALUES ({', '.join('?' for _ in columns)})"
        ),
        "Rows": (
            f"SELECT {', '.join(columns)} FROM {tableName} "
            "ORDER BY Category, Id"
        ),
        "LegacyRows": (
            f"SELECT {', '.join(columns[:-1])}, NULL AS Ranker "
            f"FROM {tableName} ORDER BY Category, Id"
        ),
        "Row": (
            f"SELECT {', '.join(columns[2:])} FROM {tableName} "
            "WHERE Category = ? AND Id = ?"
        ),
        "Columns": f"PRAGMA table_info({tableName})",
        "AddRanker": f"ALTER TABLE {tableName} ADD COLUMN Ranker TEXT",
        "Ranker": (
            f"UPDATE {tableName} SET Ranker = :Ranker "
            "WHERE Category = :Category AND Id = :Id "
            "AND Original IS :Original AND Prediction IS :Prediction "
            "AND Explanation IS :Explanation AND Guidance IS :Guidance "
            "AND Corrected IS :Corrected"
        ),
        "Decider": (
            f"UPDATE {tableName} SET Judge = ? WHERE Category = ? AND Id = ?"
        ),
    }

    for scope, fields in updates.items():
        assignments: list[str] = []

        for field in fields:
            assignments.append(f"{field} = ?")

        query[f"Loop{scope}"] = (
            f"UPDATE {tableName} SET {', '.join(assignments)} "
            "WHERE Category = ? AND Id = ?"
        )

    for agent, column in drafts.items():
        updates[agent] = [column]
        query[agent] = (
            f"UPDATE {tableName} SET {column} = ?1, "
            f"Ranker = CASE WHEN {column} IS NOT ?1 THEN NULL ELSE Ranker END "
            "WHERE Category = ? AND Id = ?"
        )
        query[f"Loop{agent}"] = query[agent]

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def create(self, connection: sqlite3.Connection) -> None:
        connection.execute(self.query["Schema"])
        connection.execute(self.query["Index"])
        self.prepare(connection)

    def hasRanker(self, connection: sqlite3.Connection) -> bool:
        return any(
            column[1] == "Ranker"
            for column in connection.execute(self.query["Columns"])
        )

    def prepare(self, connection: sqlite3.Connection) -> None:
        History().prepare(connection)

        if not self.hasRanker(connection):
            connection.execute(self.query["AddRanker"])

    def collapse(self, text: str) -> str:
        return self.pattern.sub("\n", text)

    def build(self, results: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        tuples: list[tuple[Any, ...]] = []

        for row in results:
            values: list[Any] = []

            for column in self.columns:
                value = row.get(column) if column == "Ranker" else row[column]

                if column == "Guidance" and value is not None:
                    value = self.collapse(value)

                values.append(value)

            tuples.append(tuple(values))

        return tuples

    def save(self, results: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tuples = self.build(results)

        with sqlite3.connect(self.path) as connection:
            connection.execute(Flag.query["Pragma"])
            self.create(connection)
            connection.executemany(self.query["Insert"], tuples)

    def load(self, *, withHistory: bool = False) -> list[dict[str, Any]]:
        uri = self.path.resolve().as_uri()

        with sqlite3.connect(f"{uri}?mode=ro", uri=True) as connection:
            return self.read(connection, withHistory=withHistory)

    def read(
        self, connection: sqlite3.Connection, *, withHistory: bool
    ) -> list[dict[str, Any]]:
        connection.row_factory = sqlite3.Row
        query = "Rows" if self.hasRanker(connection) else "LegacyRows"
        rows = [dict(row) for row in connection.execute(self.query[query])]

        if withHistory:
            changes = History().find(connection)

            for row in rows:
                row["ChangedAfterReport"] = changes.get(
                    (row["Category"], row["Id"]), set()
                )

        return rows

    def publish(
        self,
        select: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
        snapshot: Callable[[dict[str, Any]], None],
    ) -> list[dict[str, Any]]:
        uri = self.path.resolve().as_uri()

        with sqlite3.connect(f"{uri}?mode=rw", uri=True) as connection:
            connection.execute(Flag.query["Pragma"])
            self.prepare(connection)
            rows = self.read(connection, withHistory=True)
            selected = select(rows)

            for row in rows:
                previous = (row["Judge"], row["Report"])
                snapshot(row)
                values = (row["Judge"], row["Report"])

                if values != previous:
                    self.revise(connection, "LoopDecider", row, values)

        return selected

    def update(
        self,
        agent: str,
        row: dict[str, Any],
        values: tuple[str | None, ...],
        *,
        location: str | None = None,
    ) -> None:
        uri = self.path.resolve().as_uri()

        with sqlite3.connect(f"{uri}?mode=rw", uri=True) as connection:
            connection.execute(Flag.query["Pragma"])
            self.prepare(connection)

            self.revise(connection, agent, row, values)

            if location is not None:
                Flag(self.path).discard(
                    connection, row["Category"], row["Id"], location
                )

    def revise(
        self,
        connection: sqlite3.Connection,
        key: str,
        row: dict[str, Any],
        values: tuple[Any, ...],
        *,
        reference: dict[str, Any] | None = None,
    ) -> None:
        category, rowId = row["Category"], row["Id"]
        identity = (category, rowId)
        original = connection.execute(self.query["Row"], identity).fetchone()

        if reference is not None and (
            original is None
            or tuple(original)
            != tuple(reference[field] for field in self.columns[2:])
        ):
            Errors().fail("DE001")

        if key == "Ranker":
            updated = connection.execute(
                self.query[key], dict(row, Ranker=values[0])
            )

            if not updated.rowcount:
                Errors().fail("RA003")
        else:
            connection.execute(self.query[key], (*values, *identity))

        if original is None:
            return

        saved = connection.execute(self.query["Row"], identity).fetchone()
        history = History()

        for field, previous, current in zip(
            self.columns[2:], original, saved, strict=True
        ):
            if previous != current:
                history.save(connection, category, rowId, field, previous)

    def record(
        self,
        row: dict[str, Any],
        *,
        previous: list[dict[str, Any]],
        scope: str | None = None,
        reference: dict[str, Any] | None = None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        flags = Flag(self.path)

        with sqlite3.connect(self.path) as connection:
            connection.execute(flags.query["Pragma"])

            if scope is None:
                self.create(connection)
                fields = tuple(
                    row.get(column) if column == "Ranker" else row[column]
                    for column in self.columns
                )
                connection.execute(self.query["Insert"], fields)
            else:
                self.prepare(connection)
                values = tuple(row[column] for column in self.updates[scope])
                self.revise(
                    connection, f"Loop{scope}", row, values, reference=reference
                )

            flags.sync(connection, row, previous)

        previous[:] = row.get("Flag") or []
