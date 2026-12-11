"""Flag .db access (SQLite files in Out/, one row per processing failure)."""

import sqlite3
from pathlib import Path
from typing import Any, ClassVar

from Database.History import History


class Flag:
    tableName: ClassVar[str] = "Flag"

    columns: ClassVar[list[str]] = [
        "Category",
        "Id",
        "Location",
        "Reason",
    ]

    query: ClassVar[dict[str, str]] = {
        "Pragma": "PRAGMA foreign_keys = ON",
        "Schema": (
            f"CREATE TABLE IF NOT EXISTS {tableName} ("
            "Category TEXT NOT NULL, "
            "Id INTEGER NOT NULL, "
            "Location TEXT NOT NULL, "
            "Reason TEXT NOT NULL, "
            "PRIMARY KEY (Category, Id, Location), "
            "FOREIGN KEY (Category, Id) "
            "REFERENCES Results (Category, Id))"
        ),
        "Insert": (
            f"INSERT INTO {tableName} ({', '.join(columns)})"
            f" VALUES ({', '.join('?' for _ in columns)})"
            " ON CONFLICT (Category, Id, Location) DO UPDATE"
            " SET Reason = excluded.Reason"
        ),
        "Exists": (
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?"
        ),
        "Rows": f"SELECT Category, Id FROM {tableName} WHERE Location = ?",
        "Find": (
            f"SELECT {', '.join(columns)} FROM {tableName} "
            "WHERE Category = ? AND Id = ? ORDER BY Location"
        ),
        "Reason": (
            f"SELECT Reason FROM {tableName} "
            "WHERE Category = ? AND Id = ? AND Location = ?"
        ),
        "Delete": (
            f"DELETE FROM {tableName} "
            "WHERE Category = ? AND Id = ? AND Location = ?"
        ),
    }

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def build(self, flags: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
        tuples: list[tuple[Any, ...]] = []

        for flag in flags:
            values: list[Any] = []

            for column in self.columns:
                values.append(flag[column])

            tuples.append(tuple(values))

        return tuples

    def save(self, flags: list[dict[str, Any]]) -> None:
        if not flags:
            return

        self.path.parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(self.path) as connection:
            connection.execute(self.query["Pragma"])
            History().prepare(connection)
            connection.execute(self.query["Schema"])
            self.store(connection, flags)

    def store(
        self, connection: sqlite3.Connection, flags: list[dict[str, Any]]
    ) -> None:
        history = History()

        for category, rowId, location, reason in self.build(flags):
            identity = (category, rowId, location)
            original = connection.execute(
                self.query["Reason"], identity
            ).fetchone()
            connection.execute(self.query["Insert"], (*identity, reason))

            if original is not None:
                saved = connection.execute(
                    self.query["Reason"], identity
                ).fetchone()

                if original != saved:
                    history.save(
                        connection,
                        category,
                        rowId,
                        "Reason",
                        original[0],
                        location=location,
                    )

    def load(self, location: str) -> set[tuple[str, int]]:
        uri = self.path.resolve().as_uri()

        with sqlite3.connect(f"{uri}?mode=ro", uri=True) as connection:
            exists = connection.execute(
                self.query["Exists"], (self.tableName,)
            ).fetchone()

            if not exists:
                return set()

            return set(connection.execute(self.query["Rows"], (location,)))

    def clear(self, category: str, rowId: int, location: str) -> None:
        uri = self.path.resolve().as_uri()

        with sqlite3.connect(f"{uri}?mode=rw", uri=True) as connection:
            connection.execute(self.query["Pragma"])
            History().prepare(connection)
            self.discard(connection, category, rowId, location)

    def discard(
        self,
        connection: sqlite3.Connection,
        category: str,
        rowId: int,
        location: str,
    ) -> None:
        exists = connection.execute(
            self.query["Exists"], (self.tableName,)
        ).fetchone()

        if not exists:
            return

        identity = (category, rowId, location)
        original = connection.execute(self.query["Reason"], identity).fetchone()

        if original is not None:
            connection.execute(self.query["Delete"], identity)
            History().save(
                connection,
                category,
                rowId,
                "Reason",
                original[0],
                location=location,
            )

    def find(self, row: dict[str, Any]) -> list[dict[str, Any]]:
        uri = self.path.resolve().as_uri()

        with sqlite3.connect(f"{uri}?mode=ro", uri=True) as connection:
            connection.row_factory = sqlite3.Row
            exists = connection.execute(
                self.query["Exists"], (self.tableName,)
            ).fetchone()

            if not exists:
                return []

            records = connection.execute(
                self.query["Find"], (row["Category"], row["Id"])
            )
            return [dict(record) for record in records]

    def sync(
        self,
        connection: sqlite3.Connection,
        row: dict[str, Any],
        previous: list[dict[str, Any]],
    ) -> None:
        current = row.get("Flag") or []

        if not previous and not current:
            return

        connection.execute(self.query["Schema"])
        locations = {flag["Location"] for flag in current}

        for flag in previous:
            location = flag["Location"]

            if location not in locations:
                self.discard(connection, row["Category"], row["Id"], location)

        changes = [flag for flag in current if flag not in previous]
        self.store(connection, changes)
