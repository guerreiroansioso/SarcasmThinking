"""Procedural help and candidate formats respect existing task contracts."""

import pytest

from Tools.Coach import Classification, Coach, Pattern, Task


class CoachCases:
    @pytest.mark.parametrize("task", ["Explainer", "Guidance"])
    @pytest.mark.parametrize("classification", ["Sarcasm", "Not sarcasm"])
    @pytest.mark.parametrize(
        "pattern", ["Contrast", "Hyperbole", "Question", "Literal", "Mixed"]
    )
    def testOffersStableRelevantHelp(
        self, task: Task, classification: Classification, pattern: Pattern
    ) -> None:
        coach = Coach()
        result = coach.help(task, classification, pattern)

        assert result == coach.help(task, classification, pattern)
        assert result.task == task
        assert result.classification == classification
        assert result.pattern == pattern
        assert result.steps[:3] == coach.steps[pattern]
        assert len(result.cautions) == 3
        assert result.formats

        identifiers: set[str] = set()

        for layout in result.formats:
            identifiers.add(layout.id)
            assert layout.sentences in [1, 2]

            match task, classification:
                case "Explainer", _:
                    assert (layout.minWords, layout.maxWords) == (20, 40)
                    assert layout.actions == 0
                case "Guidance", "Sarcasm":
                    assert (layout.minWords, layout.maxWords) == (30, 55)
                    assert layout.actions in [2, 3]
                case "Guidance", "Not sarcasm":
                    assert (layout.minWords, layout.maxWords) == (30, 55)
                    assert layout.actions == 2

        assert len(identifiers) == len(result.formats)

    def testLiteralGuidanceDescribesPreservation(self) -> None:
        advice = Coach().help("Guidance", "Not sarcasm", "Literal")

        assert "preservation actions" in advice.steps[-1]
        assert "advisory, not validators" in Coach.usage
