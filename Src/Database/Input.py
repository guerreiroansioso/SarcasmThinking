"""Input .db access (SQLite files in Input/, per AGENTS.md)."""

import sqlite3
from pathlib import Path
from typing import Any, ClassVar

from Errors import Errors


class Input:
    tables: ClassVar[list[str]] = ["Generic", "Hyperbole", "Rhetorical"]

    classes: ClassVar[list[str]] = ["Sarc", "Notsarc"]

    query: ClassVar[dict[str, str]] = {
        "Tables": "SELECT name FROM sqlite_master WHERE type = 'table'",
        "Rows": (
            "SELECT '{table}' AS Category, Id, Class, Text AS Original "
            "FROM {table} LIMIT COALESCE(?, -1)"
        ),
        "Sample": (
            "SELECT '{table}' AS Category, Id, Class, Text AS Original "
            "FROM {table} WHERE Class = ? ORDER BY RANDOM() LIMIT ?"
        ),
    }

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def find(self, connection: sqlite3.Connection) -> list[str]:
        existing = {row[0] for row in connection.execute(self.query["Tables"])}

        return [table for table in self.tables if table in existing]

    def load(self, limit: int | None = None) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []

        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            tables = self.find(connection)

            if not tables:
                Errors().fail("IN001")

            for table in tables:
                statement = self.query["Rows"].format(table=table)

                rows.extend(
                    dict(row) for row in connection.execute(statement, (limit,))
                )
        return rows

    def select(self, count: int) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []

        with sqlite3.connect(self.path) as connection:
            connection.row_factory = sqlite3.Row
            tables = self.find(connection)

            if not tables:
                Errors().fail("IN001")

            for table in tables:
                statement = self.query["Sample"].format(table=table)

                for className in self.classes:
                    rows.extend(
                        dict(row)
                        for row in connection.execute(
                            statement, (className, count)
                        )
                    )
        return rows
