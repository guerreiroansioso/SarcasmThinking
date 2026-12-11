"""Tests for the binary correction verdict."""

import pytest
from pydantic import ValidationError
from pydantic_ai.models.system_one import SystemOneModel

from Agents.Decider import Comparison, Decider, Verdict
from Provider import Provider


class DeciderCases:
    def testNativeModelUsesOnlyTheComparisonAndVerdict(self) -> None:
        decider = Decider()
        assert isinstance(decider.provider.build(), SystemOneModel)
        assert decider.provider.model == Provider.decisionModel
        assert decider.agent.model is None
        assert decider.agent.deps_type is Comparison
        assert decider.agent.output_type is Verdict
        assert list(Comparison.model_fields) == ["original", "correction"]
        assert list(Verdict.model_fields) == ["correct"]

    @pytest.mark.parametrize("answer", [True, False])
    def testVerdictPreservesBoolean(self, answer: bool) -> None:
        assert Verdict(correct=answer).correct is answer

    @pytest.mark.parametrize("answer", ["Yes", "No", "true", 1, 0, None])
    def testVerdictDoesNotCoerceOtherTypes(self, answer: object) -> None:
        with pytest.raises(ValidationError):
            Verdict.model_validate({"correct": answer})
