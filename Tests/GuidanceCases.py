"""Tests for the guidance agent (LLM mocked out)."""

import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai.messages import ModelRequest, UserPromptPart

from Agents.Guard import Guard
from Agents.Guidance import Deps, Guidance
from Session import Session


@dataclasses.dataclass
class FakeRequestContext:
    messages: list[Any]


class FakeBoost:
    def __init__(
        self, label: object = "Not sarcasm", probability: object = 0.8
    ) -> None:
        self.label = label
        self.probability = probability

    def predict(self, category: str, rowId: int) -> Any:
        return SimpleNamespace(
            label=self.label, probability=self.probability, fold=1
        )


class FakeRunAgent:
    def __init__(self, outputs: list[str]) -> None:
        self.outputs = list(outputs)
        self.calls = 0
        self.depsSeen: list[Deps] = []

    def run_sync(self, statement: str, deps: Deps | None = None) -> Any:
        self.calls += 1

        if deps is not None:
            self.depsSeen.append(deps)

        return SimpleNamespace(output=self.outputs.pop(0))


@pytest.fixture
def guidance(tmp_path: Path):
    Session().set(tmp_path / "session.db")

    return Guidance(tmp_path / "Input.db")


class GuidanceCases:
    def testRoutingPrioritizesPrice(self, guidance: Guidance) -> None:
        assert guidance.settings == {
            "max_retries": 0,
            "openrouter_provider": {"sort": "price"},
            "openrouter_usage": {"include": True},
        }
        assert guidance.agent.model_settings == guidance.settings

    def testBuildNotSarcasmIncludesAnalysis(self, guidance: Guidance) -> None:
        prompt = guidance.build("Not sarcasm", "the statement", "the why")

        assert "Classification: Not sarcasm" in prompt
        assert "Statement: the statement" in prompt
        assert "the why" in prompt
        assert "not sarcastic" in prompt

    def testBuildSarcasmIncludesTaskRules(self, guidance: Guidance) -> None:
        prompt = guidance.build("Sarcasm", "the statement", "the why")

        assert "Classification: Sarcasm" in prompt
        assert "Remove only the sarcastic effect" in prompt
        assert "2 to 3 numbered items" in prompt

    def testBuildUnknownClassificationFails(self, guidance: Guidance) -> None:
        with pytest.raises(ValueError) as caught:
            guidance.build("Other", "the statement", "the why")

        assert "GU002" in str(caught.value)

    def testExamplesCoverBothLabels(self) -> None:
        assert sorted(Guidance.examples) == ["Not sarcasm", "Sarcasm"]

    def testPromptRequestsProseNotReplacementTemplate(
        self, guidance: Guidance
    ) -> None:
        prompt = guidance.build("Sarcasm", "the statement", "the why")

        assert "one flowing paragraph of 30 to 55 words" in prompt
        assert "blank line and the numbered list" in prompt
        assert "not replacement commands" in prompt
        assert (
            "Replace <excerpt> with <replacement>" not in Guidance.instructions
        )
        assert "Answer in order" not in prompt
        assert "Quotations are optional" in Guidance.instructions

    def testNotSarcasmPreservesWording(self, guidance: Guidance) -> None:
        prompt = guidance.build("Not sarcasm", "the statement", "the why")

        assert "Do not propose any edits" in prompt
        assert "exactly two numbered actions" in prompt
        assert "Write direction, never critique" not in prompt

    def testOutputBeginsWithSubject(self) -> None:
        assert "one complete grammatical sentence" in Guidance.output
        assert "check" not in Guidance.output

    @pytest.mark.parametrize("classification", ["Sarcasm", "Not sarcasm"])
    def testExamplesArePairedAndGrounded(
        self, guidance: Guidance, classification: str
    ) -> None:
        examples = Guidance.examples[classification].split("\n\nStatement: ")

        for example in examples:
            statement, output = example.split("\nResponse:\n")
            statement = statement.removeprefix("Statement: ")
            paragraph, actions = output.split("\n\n")
            items = actions.splitlines()
            expected = 3 if classification == "Sarcasm" else 2

            assert 30 <= len(paragraph.split()) <= 55
            assert len(items) == expected
            assert guidance.verifier.verifyQuotes(output, statement) is None
            assert (
                guidance.verifier.verifySubstitutions(output, statement) is None
            )
            assert guidance.verifier.verifyPunctuation(output) is None

            for number, item in enumerate(items, start=1):
                assert item.startswith(f"{number}. ")
                assert 2 <= len(item.split()) - 1 <= 6

            guidance.agent = FakeRunAgent(  # type: ignore[assignment]
                [output]
            )

            assert guidance.guide("Generic", 1, statement, "analysis") == output
            assert guidance.agent.calls == 1  # type: ignore[attr-defined]

    def testGuideFailsOnBlankStatement(self, guidance: Guidance) -> None:
        with pytest.raises(ValueError) as caught:
            guidance.guide("Generic", 1, "  ", "analysis")

        assert "GU001" in str(caught.value)

    def testGuideFailsOnBlankAnalysis(self, guidance: Guidance) -> None:
        with pytest.raises(ValueError) as caught:
            guidance.guide("Generic", 1, "statement", "   ")

        assert "GU001" in str(caught.value)

    def testGuideReturnsOutput(self, guidance: Guidance) -> None:
        guidance.agent = FakeRunAgent(  # type: ignore[assignment]
            [
                (
                    "red blue green plain guidance text that describes how "
                    "to remove the mocking tone and state the same "
                    "criticism directly and plainly for the reader while "
                    "keeping the substance of the point intact "
                    "throughout\n\n1. Keep the criticism\n2. State it plainly"
                )
            ]
        )
        output = guidance.guide("Generic", 1, "statement", "analysis")

        assert output == (
            "Red blue green plain guidance text that describes how "
            "to remove the mocking tone and state the same criticism "
            "directly and plainly for the reader while keeping the "
            "substance of the point intact throughout\n\n"
            "1. Keep the criticism\n"
            "2. State it plainly"
        )

    @pytest.mark.parametrize(
        ("draft", "issue"),
        [
            ("Red blue green has a; mark", "semicolon"),
            (
                (
                    "Red blue green Replace it is logically impossible "
                    "to have no beliefs with it is logically impossible "
                    "to have no beliefs."
                ),
                "identical",
            ),
        ],
    )
    def testGuideKeepsFirstDraftAndReportsIssue(
        self, guidance: Guidance, draft: str, issue: str
    ) -> None:
        statement = "it is logically impossible to have no beliefs"
        agent = FakeRunAgent([draft])
        guidance.agent = agent  # type: ignore[assignment]
        output = guidance.guide("Generic", 1, statement, "analysis")
        feedback = guidance.verify(output, statement, "Not sarcasm")

        assert output == draft
        assert agent.calls == 1
        assert feedback is not None
        assert issue in feedback

    def testVerifyPunctuation(self, guidance: Guidance) -> None:
        assert guidance.verifier.verifyPunctuation("a;b") is not None
        assert guidance.verifier.verifyPunctuation("a—b") is not None
        assert guidance.verifier.verifyPunctuation("clean text") is None


class GuardCases:
    def makeGuard(
        self, label: object = "Sarcasm", probability: object = 0.7
    ) -> Guard[Deps]:
        def build(predicted: str, deps: Deps) -> str:
            return f"PROMPT|{predicted}|{deps.statement}|{deps.analysis}"

        guard = Guard(
            build=build,
            inputFile=Path("Input.db"),
            invalidLabel="GU002",
            invalidProbability="GU003",
            rewriteFailed="GU004",
            agent="Guidance",
        )
        guard.boost = FakeBoost(label, probability)  # type: ignore[assignment]

        return guard

    def testFillSetsClassificationAndPrompt(self) -> None:
        guard = self.makeGuard("Sarcasm", 0.6)
        deps = Deps(category="Generic", rowId=1, statement="s", analysis="a")

        prompt = guard.fill(deps)

        assert deps.classification == "Sarcasm"
        assert deps.probability == 0.6
        assert prompt == "PROMPT|Sarcasm|s|a"

    def testFillRejectsUnknownLabel(self) -> None:
        guard = self.makeGuard("Weird", 0.5)
        deps = Deps(category="Generic", rowId=1, statement="s", analysis="a")

        with pytest.raises(ValueError) as caught:
            guard.fill(deps)

        assert "GU002" in str(caught.value)

    def testFillRejectsBadProbability(self) -> None:
        guard = self.makeGuard("Sarcasm", 2.0)
        deps = Deps(category="Generic", rowId=1, statement="s", analysis="a")

        with pytest.raises(ValueError) as caught:
            guard.fill(deps)

        assert "GU003" in str(caught.value)

    def testFillRejectsNanProbability(self) -> None:
        guard = self.makeGuard("Sarcasm", float("nan"))
        deps = Deps(category="Generic", rowId=1, statement="s", analysis="a")

        with pytest.raises(ValueError) as caught:
            guard.fill(deps)

        assert "GU003" in str(caught.value)

    def testAppendWithoutFeedback(self) -> None:
        guard = self.makeGuard()
        deps = Deps(category="Generic", rowId=1, statement="s", analysis="a")

        assert guard.append("PROMPT", deps) == "PROMPT"

    def testAppendWithFeedback(self) -> None:
        guard = self.makeGuard()
        deps = Deps(
            category="Generic",
            rowId=1,
            statement="s",
            analysis="a",
            feedback="fix this",
        )

        result = guard.append("PROMPT", deps)

        assert "fix this" in result
        assert "Rewrite fixing exactly that." in result

    def testReplaceParts(self) -> None:
        guard = self.makeGuard()
        message = ModelRequest(parts=[UserPromptPart(content="old")])

        parts, found = guard.replaceParts(message, "new")

        assert found is True
        assert parts[0].content == "new"  # type: ignore[attr-defined]

    def testRewriteFailsWithoutUserPrompt(self) -> None:
        guard = self.makeGuard()

        with pytest.raises(ValueError) as caught:
            guard.rewrite([ModelRequest(parts=[])], "new")

        assert "GU004" in str(caught.value)

    def testBeforeModelRequestReturnsUnchangedWhenClassified(self) -> None:
        import asyncio

        guard = self.makeGuard()
        deps = Deps(
            category="Generic",
            rowId=1,
            statement="s",
            analysis="a",
            classification="Sarcasm",
        )
        ctx = SimpleNamespace(deps=deps)
        requestContext = FakeRequestContext(messages=[])

        result = asyncio.run(
            guard.before_model_request(ctx, requestContext)  # type: ignore[arg-type]
        )

        assert result is requestContext

    def testBeforeModelRequestFillsAndRewrites(self) -> None:
        import asyncio

        guard = self.makeGuard("Sarcasm", 0.6)
        deps = Deps(category="Generic", rowId=1, statement="s", analysis="a")
        ctx = SimpleNamespace(deps=deps)
        request = ModelRequest(parts=[UserPromptPart(content="old")])
        requestContext = FakeRequestContext(messages=[request])

        result = asyncio.run(
            guard.before_model_request(ctx, requestContext)  # type: ignore[arg-type]
        )

        assert deps.classification == "Sarcasm"
        assert result.messages[0].parts[0].content == "PROMPT|Sarcasm|s|a"  # type: ignore[attr-defined]
