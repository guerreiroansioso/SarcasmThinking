"""Opening history access (SQLite session .db files in Out/)."""

import sqlite3
from pathlib import Path
from typing import ClassVar

from Errors import Errors


class Opening:
    limit: ClassVar[int] = 30

    query: ClassVar[dict[str, str]] = {
        "Schema": (
            "CREATE TABLE IF NOT EXISTS {table} ("
            "Id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "Opening TEXT NOT NULL)"
        ),
        "Insert": "INSERT INTO {table} (Opening) VALUES (?)",
        "Read": "SELECT Opening FROM {table} ORDER BY Id DESC LIMIT {limit}",
        "Last": "SELECT COALESCE(MAX(Id), 0) FROM {table}",
        "Latest": "SELECT Opening FROM {table} ORDER BY Id DESC LIMIT 1",
        "Prune": (
            "DELETE FROM {table} WHERE Id NOT IN "
            "(SELECT Id FROM {table} "
            "ORDER BY Id DESC LIMIT {limit})"
        ),
    }

    def __init__(self, path: str | Path, agent: str) -> None:
        if not agent.isalpha():
            Errors().fail("OP003")

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.agent = agent
        self.table = f"Opening{agent}"

    def create(self) -> None:
        statement = self.query["Schema"].format(table=self.table)

        with sqlite3.connect(self.path) as connection:
            connection.execute(statement)

    def read(self) -> list[str]:
        statement = self.query["Read"].format(
            table=self.table, limit=self.limit
        )

        with sqlite3.connect(self.path) as connection:
            rows = connection.execute(statement).fetchall()

        return [row[0] for row in rows]

    def last(self) -> int:
        statement = self.query["Last"].format(table=self.table)

        with sqlite3.connect(self.path) as connection:
            row = connection.execute(statement).fetchone()

        return int(row[0])

    def latest(self) -> str | None:
        statement = self.query["Latest"].format(table=self.table)

        with sqlite3.connect(self.path) as connection:
            row = connection.execute(statement).fetchone()

        return row[0] if row is not None else None

    def save(self, opening: str) -> None:
        insert = self.query["Insert"].format(table=self.table)
        prune = self.query["Prune"].format(table=self.table, limit=self.limit)

        with sqlite3.connect(self.path) as connection:
            connection.execute(insert, (opening,))
            connection.execute(prune)
