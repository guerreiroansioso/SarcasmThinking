"""Tests for the explainer agent (LLM mocked out)."""

import asyncio
import dataclasses
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    SystemPromptPart,
    UserPromptPart,
)

from Agents.Explainer import Deps, Explainer
from Agents.Guard import Guard
from Session import Session


@dataclasses.dataclass
class FakeContext:
    messages: list[Any]


class FakeBoost:
    def __init__(
        self,
        label: str = "Sarcasm",
        probability: object = 0.9,
    ) -> None:
        self.label = label
        self.probability = probability
        self.calls: list[tuple[str, int]] = []

    def predict(self, category: str, rowId: int) -> Any:
        self.calls.append((category, rowId))

        return SimpleNamespace(
            label=self.label,
            probability=self.probability,
            fold=1,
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
def explainer(tmp_path: Path):
    Session().set(tmp_path / "session.db")

    return Explainer(tmp_path / "Input.db")


class ExplainerCases:
    def testRoutingPrioritizesPrice(self, explainer: Explainer) -> None:
        assert explainer.settings == {
            "max_retries": 0,
            "openrouter_provider": {"sort": "price"},
            "openrouter_usage": {"include": True},
        }
        assert explainer.agent.model_settings == explainer.settings

    def testBuildIncludesSarcasmExample(self, explainer: Explainer) -> None:
        prompt = explainer.build("Sarcasm", "some statement")

        assert "Classification: Sarcasm" in prompt
        assert "Statement: some statement" in prompt
        assert "Begin with the specific subject" in prompt
        assert "Do not write the classification prefix" in prompt
        assert Explainer.examples["Sarcasm"] in prompt

    def testBuildIncludesNotSarcasmExample(self, explainer: Explainer) -> None:
        prompt = explainer.build("Not sarcasm", "some statement")

        assert "Classification: Not sarcasm" in prompt
        assert Explainer.examples["Not sarcasm"] in prompt

    def testBuildUnknownClassificationFails(self, explainer: Explainer) -> None:
        with pytest.raises(ValueError) as caught:
            explainer.build("Other", "some statement")

        assert "EX003" in str(caught.value)

    def testExamplesCoverBothLabels(self) -> None:
        assert sorted(Explainer.examples) == ["Not sarcasm", "Sarcasm"]

    def testPromptRequestsCompactProse(self, explainer: Explainer) -> None:
        prompt = explainer.build("Sarcasm", "some statement")

        assert "one sentence of 20 to 40 words" in prompt
        assert "Answer in order" not in prompt
        assert "Two or three short sentences" not in prompt
        assert "analytical checklist" in Explainer.instructions
        assert "Quotations are optional" in Explainer.instructions

    def testOutputIsPartOfCompleteSentence(self) -> None:
        assert "one complete grammatical sentence" in Explainer.output
        assert "check" not in Explainer.output

    @pytest.mark.parametrize("classification", ["Sarcasm", "Not sarcasm"])
    def testExamplesArePairedAndGrounded(
        self, explainer: Explainer, classification: str
    ) -> None:
        examples = Explainer.examples[classification].split("\n\n")

        for example in examples:
            statement, output = example.split("\nResponse: ")
            statement = statement.removeprefix("Statement: ")

            assert 20 <= len(output.split()) <= 40
            assert not output.startswith(f"{classification}:")
            assert explainer.verifier.verifyQuotes(output, statement) is None
            assert explainer.verifier.verifyPunctuation(output) is None

            explainer.agent = FakeRunAgent(  # type: ignore[assignment]
                [output]
            )

            assert explainer.explain("Generic", 1, statement) == output
            assert explainer.agent.calls == 1  # type: ignore[attr-defined]

    def testVerifyPunctuationDetectsSemicolon(
        self, explainer: Explainer
    ) -> None:
        problem = explainer.verifier.verifyPunctuation("has a; inside")

        assert problem is not None
        assert "semicolon" in problem

    def testVerifyPunctuationDetectsEmDash(self, explainer: Explainer) -> None:
        problem = explainer.verifier.verifyPunctuation("has a — inside")

        assert problem is not None
        assert "em-dash" in problem

    def testVerifyPunctuationClean(self, explainer: Explainer) -> None:
        assert (
            explainer.verifier.verifyPunctuation("clean, plain text.") is None
        )

    def testExplainFailsOnBlankStatement(self, explainer: Explainer) -> None:
        with pytest.raises(ValueError) as caught:
            explainer.explain("Generic", 1, "   ")

        assert "EX002" in str(caught.value)

    def testExplainReturnsOutput(self, explainer: Explainer) -> None:
        explainer.agent = FakeRunAgent(  # type: ignore[assignment]
            [
                (
                    "red blue green plain explanation that keeps the "
                    "analysis grounded in the literal subject of the "
                    "statement while naming the real effect plainly and "
                    "directly for the reader to follow"
                )
            ]
        )
        output = explainer.explain("Generic", 1, "statement")

        assert output == (
            "Red blue green plain explanation that keeps the analysis "
            "grounded in the literal subject of the statement while naming "
            "the real effect plainly and directly for the reader to follow"
        )

    @pytest.mark.parametrize(
        ("draft", "issue"),
        [
            ("Red blue green has a; problem", "semicolon"),
            (
                'Red blue green claims "zqx vvv excerpt" mocks',
                "zqx vvv excerpt",
            ),
        ],
    )
    def testExplainKeepsFirstDraftAndReportsIssue(
        self, explainer: Explainer, draft: str, issue: str
    ) -> None:
        agent = FakeRunAgent([draft])
        explainer.agent = agent  # type: ignore[assignment]
        output = explainer.explain("Generic", 1, "statement")
        feedback = explainer.verify(output, "statement", "Not sarcasm")

        assert output == draft
        assert agent.calls == 1
        assert feedback is not None
        assert issue in feedback


class GuardCases:
    def makeGuard(
        self, label: object = "Sarcasm", probability: object = 0.9
    ) -> Guard[Deps]:
        def build(predicted: str, deps: Deps) -> str:
            return f"PROMPT|{predicted}|{deps.statement}"

        guard = Guard(
            build=build,
            inputFile=Path("Input.db"),
            invalidLabel="EX003",
            invalidProbability="EX004",
            rewriteFailed="EX005",
            agent="Explainer",
        )
        guard.boost = FakeBoost(label, probability)  # type: ignore[assignment]

        return guard

    @pytest.mark.parametrize(
        ("label", "probability"),
        [("Sarcasm", 0.75), ("Not sarcasm", 0.1)],
    )
    def testFillSetsClassificationAndBuildsPrompt(
        self, label: str, probability: float
    ) -> None:
        guard = self.makeGuard(label, probability)
        deps = Deps(category="Generic", rowId=1, statement="s")

        prompt = guard.fill(deps)

        assert deps.classification == label
        assert deps.probability == probability
        assert prompt == f"PROMPT|{label}|s"
        assert guard.boost.calls == [("Generic", 1)]  # type: ignore[attr-defined]

    def testFillRejectsUnknownLabel(self) -> None:
        guard = self.makeGuard("Weird", 0.5)
        deps = Deps(category="Generic", rowId=1, statement="s")

        with pytest.raises(ValueError) as caught:
            guard.fill(deps)

        assert "EX003" in str(caught.value)

    def testFillRejectsNonFiniteProbability(self) -> None:
        guard = self.makeGuard("Sarcasm", float("nan"))
        deps = Deps(category="Generic", rowId=1, statement="s")

        with pytest.raises(ValueError) as caught:
            guard.fill(deps)

        assert "EX004" in str(caught.value)

    def testFillRejectsOutOfRangeProbability(self) -> None:
        guard = self.makeGuard("Sarcasm", 1.5)
        deps = Deps(category="Generic", rowId=1, statement="s")

        with pytest.raises(ValueError) as caught:
            guard.fill(deps)

        assert "EX004" in str(caught.value)

    def testAppendWithoutFeedbackReturnsPrompt(self) -> None:
        guard = self.makeGuard()
        deps = Deps(category="Generic", rowId=1, statement="s")

        assert guard.append("PROMPT", deps) == "PROMPT"

    def testAppendWithFeedbackAppendsRewriteNote(self) -> None:
        guard = self.makeGuard()
        deps = Deps(
            category="Generic", rowId=1, statement="s", feedback="fix this"
        )

        result = guard.append("PROMPT", deps)

        assert result.startswith("PROMPT\n")
        assert "fix this" in result
        assert "Rewrite fixing exactly that." in result

    def testReplacePartsSwapsUserPrompt(self) -> None:
        guard = self.makeGuard()
        message = ModelRequest(parts=[UserPromptPart(content="old")])

        parts, found = guard.replaceParts(message, "new")

        assert found is True
        assert parts[0].content == "new"  # type: ignore[attr-defined]

    def testReplacePartsWithoutUserPrompt(self) -> None:
        guard = self.makeGuard()
        message = ModelRequest(parts=[SystemPromptPart(content="sys")])

        parts, found = guard.replaceParts(message, "new")

        assert found is False
        assert parts[0].content == "sys"  # type: ignore[attr-defined]

    def testRewriteReplacesFirstModelRequest(self) -> None:
        guard = self.makeGuard()
        request = ModelRequest(parts=[UserPromptPart(content="old")])
        messages = [ModelResponse(parts=[]), request]

        rewritten = guard.rewrite(messages, "new")

        assert rewritten[0] is messages[0]
        assert rewritten[1] is not request
        assert rewritten[1].parts[0].content == "new"  # type: ignore[attr-defined]

    def testRewriteWithoutUserPromptFails(self) -> None:
        guard = self.makeGuard()
        messages: list[ModelMessage] = [
            ModelRequest(parts=[SystemPromptPart(content="sys")]),
        ]

        with pytest.raises(ValueError) as caught:
            guard.rewrite(messages, "new")

        assert "EX005" in str(caught.value)

    def testRewriteWithoutModelRequestFails(self) -> None:
        guard = self.makeGuard()

        with pytest.raises(ValueError) as caught:
            guard.rewrite([ModelResponse(parts=[])], "new")

        assert "EX005" in str(caught.value)

    def testBeforeModelRequestReturnsUnchangedWhenClassified(self) -> None:
        guard = self.makeGuard()
        deps = Deps(
            category="Generic",
            rowId=1,
            statement="s",
            classification="Sarcasm",
        )
        ctx = SimpleNamespace(deps=deps)
        requestContext = FakeContext(messages=[])

        result = asyncio.run(
            guard.before_model_request(ctx, requestContext)  # type: ignore[arg-type]
        )

        assert result is requestContext

    def testBeforeModelRequestFillsAndRewrites(self) -> None:
        guard = self.makeGuard("Sarcasm", 0.9)
        deps = Deps(category="Generic", rowId=1, statement="s")
        ctx = SimpleNamespace(deps=deps)
        request = ModelRequest(parts=[UserPromptPart(content="old")])
        requestContext = FakeContext(messages=[request])

        result = asyncio.run(
            guard.before_model_request(ctx, requestContext)  # type: ignore[arg-type]
        )

        assert deps.classification == "Sarcasm"
        assert result.messages[0].parts[0].content == "PROMPT|Sarcasm|s"  # type: ignore[attr-defined]

    def testComposePrependsClassification(self, explainer: Explainer) -> None:
        output = explainer.compose("body text", "Sarcasm")

        assert output == "Sarcasm: Body text"

    def testComposeWithoutClassificationReturnsRemainder(
        self, explainer: Explainer
    ) -> None:
        output = explainer.compose("body text", "")

        assert output == "Body text"
