"""Render the Harness results as plain text without calling any agents."""

from __future__ import annotations

import json
from typing import Any, ClassVar


class Report:
    legacyTitles: ClassVar[list[str]] = ["Harness: Report", "Hardness: Report"]
    pending: ClassVar[str] = "Pending"
    unavailable: ClassVar[str] = "Unavailable"
    separator: ClassVar[str] = "\n\n--- Next attempt ---\n"
    rankingPrefix: ClassVar[str] = "Ranker: "
    rankingIndent: ClassVar[str] = " " * len(rankingPrefix)
    fields: ClassVar[list[tuple[str, str]]] = [
        ("Original", "Original"),
        ("Predict", "Prediction"),
        ("Explainer", "Explanation"),
        ("Guidance", "Guidance"),
        ("Correction", "Corrected"),
    ]

    def render(
        self, value: Any, column: str, *, multiline: bool = False
    ) -> str:
        missing = value is None or (
            column == "Corrected" and value == self.pending
        )

        if missing:
            return self.pending

        if multiline and isinstance(value, str) and "\n" in value:
            parts: list[str] = []

            for line in value.split("\n"):
                parts.append(json.dumps(line, ensure_ascii=False)[1:-1])

            return '"' + "\n".join(parts) + '"'

        return json.dumps(value, ensure_ascii=False)

    def indentRanking(self, ranking: list[str]) -> str:
        if not ranking:
            return ""

        first, *remaining = ranking
        lines = [first]

        for line in remaining:
            lines.append(
                self.rankingIndent + line.removeprefix(self.rankingPrefix)
            )

        return "\n".join(lines)

    def expandRanking(self, text: str) -> list[str]:
        if not text:
            return []

        lines: list[str] = []
        ranking = False

        for line in self.split(text):
            if ranking and line.startswith(self.rankingIndent):
                line = self.rankingPrefix + line.removeprefix(
                    self.rankingIndent
                )

            ranking = line.startswith(self.rankingPrefix)
            lines.append(line)

        return lines

    def create(self, result: dict[str, Any], ranking: list[str]) -> str:
        sections: list[str] = []

        for label, column in self.fields:
            text = self.render(result.get(column), column, multiline=True)
            sections.append(f"{label}: {text}")

        sections.append(
            self.indentRanking(ranking) or f"Ranker: {self.pending}"
        )
        sections.append(f"Judge: {result['Judge'] or self.pending}")
        return "\n\n".join(sections)

    def latest(self, report: str | None) -> str:
        text = report or ""

        if self.separator not in text:
            return text

        lines = self.split(text)
        marker = self.separator.strip()
        start = 0

        for index in range(1, len(lines) - 1):
            if lines[index] == marker and lines[index - 1] == "":
                start = index + 1

        return "\n".join(lines[start:])

    def split(self, report: str) -> list[str]:
        """Keep quoted fields together even when they span several lines."""
        decoder = json.JSONDecoder(strict=False)
        lines: list[str] = []
        start = 0

        while True:
            end = report.find("\n", start)

            if end == -1:
                lines.append(report[start:])
                return lines

            label = report.find(": ", start, end)
            value = label + 2

            if label != -1 and report[value] == '"':
                try:
                    _, stop = decoder.raw_decode(report, value)
                except json.JSONDecodeError:
                    stop = end

                if stop == len(report) or report[stop] == "\n":
                    end = stop

            lines.append(report[start:end])

            if end == len(report):
                return lines

            start = end + 1

    def read(self, report: str) -> dict[str, str]:
        fields: dict[str, str] = {}

        for line in self.split(report):
            label, separator, value = line.partition(": ")

            if separator:
                fields[label] = value.replace("\n", "\\n")

        if "Boost" in fields:
            fields.setdefault("Predict", fields["Boost"])

        return fields

    def recognizes(self, report: str) -> bool:
        latest = self.latest(report)

        if latest.partition("\n")[0] in self.legacyTitles:
            return True

        fields = self.read(latest)
        return (
            all(label in fields for label, _ in self.fields)
            and "Ranker" in fields
            and fields.get("Judge") in ["Yes", "No", self.pending]
        )

    def redact(self, report: str) -> str:
        lines: list[str] = []

        for line in self.split(report):
            label, separator, _ = line.partition(": ")
            protected = label == "Class" or (
                label.startswith("Failure (") and label.endswith(")")
            )

            if separator and protected:
                line = f"{label}: Withheld"

            lines.append(line)

        return "\n".join(lines)
