"""Tools usage access (SQLite session .db files in Out/)."""

import sqlite3
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from pydantic import BaseModel

from Tools.Coach import Advice
from Tools.Examples import Example
from Tools.Inspector import Inspection

T = TypeVar("T")


class Tools:
    tableName: ClassVar[str] = "Tools"

    columns: ClassVar[list[str]] = [
        "Category",
        "Id",
        "Agent",
        "Tool",
        "Timestamp",
        "Error",
        "Input",
        "Output",
    ]

    query: ClassVar[dict[str, str]] = {
        "Schema": (
            f"CREATE TABLE IF NOT EXISTS {tableName} ("
            "Category TEXT NOT NULL, "
            "Id INTEGER NOT NULL, "
            "Agent TEXT NOT NULL, "
            "Tool TEXT NOT NULL, "
            "Timestamp TEXT NOT NULL, "
            "Error TEXT, "
            "Input TEXT NOT NULL, "
            "Output TEXT)"
        ),
        "Insert": (
            f"INSERT INTO {tableName} ({', '.join(columns)})"
            f" VALUES ({', '.join('?' for _ in columns)})"
        ),
    }

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def stamp(self) -> str:
        return datetime.now(UTC).isoformat(timespec="seconds")

    def values(
        self,
        category: str,
        rowId: int,
        agent: str,
        tool: str,
        error: str | None,
        input: str = "No arguments.",
        output: str | None = None,
    ) -> list[Any]:
        return [
            category,
            rowId,
            agent,
            tool,
            self.stamp(),
            error,
            input,
            output,
        ]

    def log(
        self,
        category: str,
        rowId: int,
        agent: str,
        tool: str,
        error: str | None,
        input: str = "No arguments.",
        output: str | None = None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(self.path) as connection:
            connection.execute(self.query["Schema"])
            connection.execute(
                self.query["Insert"],
                self.values(category, rowId, agent, tool, error, input, output),
            )

    def trace(
        self,
        category: str,
        rowId: int,
        agent: str,
        tool: str,
        call: Callable[[], T],
        input: str = "No arguments.",
    ) -> T:
        try:
            result = call()
        except Exception as error:
            self.log(category, rowId, agent, tool, str(error), input)

            raise

        self.log(category, rowId, agent, tool, None, input, self.render(result))

        return result

    def render(self, value: object) -> str:
        """Render tool data with fixed text templates, never JSON."""
        match value:
            case Inspection():
                counts: dict[str, int] = {}

                for element in value.elements:
                    counts[element.kind] = counts.get(element.kind, 0) + 1

                elements: list[str] = []

                for kind, count in counts.items():
                    elements.append(f"{kind}: {count}")

                return (
                    f"Words: {value.words} | Characters: {value.characters} | "
                    f"Lines: {value.lines} | "
                    f"Numbered items: {value.numberedItems}\n"
                    f"Surface elements: {', '.join(elements) or 'None'}."
                )
            case Advice():
                lines = ["Steps:"]

                for step in value.steps:
                    lines.append(f"- {step}")

                lines.append("Cautions:")

                for caution in value.cautions:
                    lines.append(f"- {caution}")

                formats: list[str] = []

                for layout in value.formats:
                    formats.append(layout.id)

                lines.append(f"Formats: {', '.join(formats)}.")

                return "\n".join(lines)
            case Example():
                return (
                    f"{value.classification} ({value.pattern})\n"
                    f"Statement: {value.statement}\n"
                    f"Explanation: {value.explanation}\n"
                    f"Guidance: {value.guidance}"
                )
            case BaseModel():
                return self.render(value.model_dump())
            case dict():
                return self.summarize(value)
            case list() | tuple():
                lines = []

                for index, item in enumerate(value, start=1):
                    lines.append(f"{index}. {self.render(item)}")

                return "\n".join(lines) or "None."
            case bool():
                return "Yes" if value else "No"
            case None:
                return "None"
            case _:
                return str(value)

    def summarize(self, value: dict[str, Any]) -> str:
        match value:
            case {
                "choices": list() as choices,
                "uncertainty": str() as uncertainty,
            }:
                lines = []

                for choice in choices:
                    lines.append(self.render(choice))

                lines.append(f"Uncertainty: {uncertainty}")

                return "\n".join(lines)
            case {
                "id": str() as name,
                "rank": int() as rank,
                "score": int() as score,
                "reason": str() as reason,
                "probability": (float() | int()) as probability,
            }:
                return (
                    f"{rank}. {name}: {score}/100; "
                    f"probability {probability:.1%}. {reason}"
                )
            case {
                "decisions": list() as decisions,
                "limitations": str() as limitations,
            }:
                lines = []

                for decision in decisions:
                    lines.append(self.render(decision))

                lines.append(f"Limitations: {limitations}")

                return "\n".join(lines)
            case {
                "id": str() as name,
                "answer": bool() as answer,
                "applicable": bool() as applicable,
                "supported": bool() as supported,
                "evidence": list() as evidence,
                "reason": str() as reason,
            }:
                return (
                    f"{name}: {self.render(answer)} | "
                    f"Applicable: {self.render(applicable)} | "
                    f"Supported: {self.render(supported)}\n"
                    f"Reason: {reason}\nEvidence: {self.render(evidence)}"
                )
            case _:
                lines = []

                for key, item in value.items():
                    lines.append(
                        f"{key[:1].upper()}{key[1:]}: {self.render(item)}"
                    )

                return "\n".join(lines) or "No arguments."
