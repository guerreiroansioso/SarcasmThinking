"""Opening candidate tool for recent-use history."""

from pathlib import Path

from Database.Opening import Opening as DatabaseOpening
from Errors import Errors


class Opening:
    def __init__(self, path: str | Path, agent: str) -> None:
        self.database = DatabaseOpening(path, agent)

    def create(self) -> None:
        self.database.create()

    def last(self) -> int:
        return self.database.last()

    def latest(self) -> str | None:
        return self.database.latest()

    def check(self, opening: str) -> str:
        try:
            self.validate(opening)
        except ValueError:
            return (
                "That opening is not valid. Use exactly three words, "
                "then try again."
            )

        recent = self.database.read()

        if opening in recent:
            recentList = "\n".join(f"- {item}" for item in recent)

            return (
                "Opening already used recently. None of the recent "
                "openings can be used. Choose a different three-word opening.\n"
                f"Recent openings:\n{recentList}"
            )

        self.database.save(opening)

        return f"Opening recorded: {opening}"

    def validate(self, opening: str) -> None:
        words = opening.split()

        if len(words) != 3 or " ".join(words) != opening:
            Errors().fail("OP002")
