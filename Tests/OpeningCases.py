"""Tests for the Opening history database."""

from pathlib import Path

import pytest

from Database.Opening import Opening


class OpeningCases:
    def testAgentNameMustBeLetters(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError) as caught:
            Opening(tmp_path / "session.db", "Explainer1")

        assert "OP003" in str(caught.value)

    def testAgentNameRejectsEmpty(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            Opening(tmp_path / "session.db", "")

    def testAgentNameRejectsSpaces(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError):
            Opening(tmp_path / "session.db", "my agent")

    def testCreateMakesTableIdempotently(self, tmp_path: Path) -> None:
        opening = Opening(tmp_path / "session.db", "Explainer")

        opening.create()
        opening.create()

        assert opening.last() == 0

    def testSaveAndReadNewestFirst(self, tmp_path: Path) -> None:
        opening = Opening(tmp_path / "session.db", "Explainer")

        opening.create()

        for word in ["alpha bravo charlie", "delta echo foxtrot"]:
            opening.save(word)

        assert opening.read() == ["delta echo foxtrot", "alpha bravo charlie"]

    def testLastCountsAllInserts(self, tmp_path: Path) -> None:
        opening = Opening(tmp_path / "session.db", "Explainer")

        opening.create()

        opening.save("alpha bravo charlie")
        opening.save("delta echo foxtrot")

        assert opening.last() == 2

    def testLatestReturnsNewest(self, tmp_path: Path) -> None:
        opening = Opening(tmp_path / "session.db", "Explainer")

        opening.create()
        opening.save("alpha bravo charlie")
        opening.save("delta echo foxtrot")

        assert opening.latest() == "delta echo foxtrot"

    def testLatestEmptyReturnsNone(self, tmp_path: Path) -> None:
        opening = Opening(tmp_path / "session.db", "Explainer")

        opening.create()

        assert opening.latest() is None

    def testSavePrunesToLimit(self, tmp_path: Path) -> None:
        opening = Opening(tmp_path / "session.db", "Explainer")

        opening.create()

        for index in range(Opening.limit + 5):
            opening.save(f"word{index}alpha bravo")

        recent = opening.read()

        assert len(recent) == Opening.limit
        assert opening.last() == Opening.limit + 5
        assert recent[0] == f"word{Opening.limit + 4}alpha bravo"
        assert recent[-1] == "word5alpha bravo"

    def testAgentsUseSeparateTables(self, tmp_path: Path) -> None:
        path = tmp_path / "session.db"
        explainer = Opening(path, "Explainer")
        guidance = Opening(path, "Guidance")

        explainer.create()
        guidance.create()
        explainer.save("alpha bravo charlie")

        assert guidance.last() == 0
        assert guidance.latest() is None
        assert explainer.last() == 1

    def testCreatesParentDirectories(self, tmp_path: Path) -> None:
        path = tmp_path / "deep" / "nested" / "session.db"

        Opening(path, "Explainer")

        assert path.parent.is_dir()

    def testAcceptsStringPath(self, tmp_path: Path) -> None:
        opening = Opening(str(tmp_path / "session.db"), "Explainer")

        opening.create()

        assert opening.last() == 0

    def testReadLimitIsThirty(self) -> None:
        assert Opening.limit == 30
