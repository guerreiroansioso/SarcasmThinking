"""Correction tests using local Pydantic AI models, without network calls."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel

from Agents.Boost import Prediction
from Agents.Correction import Correction, Deps
from Session import Session


class CorrectionCases:
    @pytest.fixture(name="correction")
    def make(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> Correction:
        Session().set(tmp_path / "session.db")
        instance = Correction(tmp_path / "Input.db")

        def predict(category: str, rowId: int) -> Prediction:
            assert (category, rowId) == ("Generic", 7)

            return Prediction(label="Sarcasm", probability=0.9, fold=2)

        monkeypatch.setattr(instance.guard.boost, "predict", predict)

        return instance

    def testRequiresSession(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="SE001"):
            Correction(tmp_path / "Input.db")

    def testUsesSharedSettings(self, correction: Correction) -> None:
        assert correction.settings == {
            "max_retries": 0,
            "openrouter_provider": {"sort": "price"},
            "openrouter_usage": {"include": True},
        }
        assert correction.agent.model_settings == correction.settings

    def testBuildIncludesOriginalAndContext(
        self, correction: Correction
    ) -> None:
        deps = Deps(
            category="Generic",
            rowId=7,
            statement="Wonderful, another delay.",
            analysis="Ironic praise criticizes the delay.",
            guidance="State frustration directly.",
        )

        prompt = correction.build("Sarcasm", deps)

        assert "Classification: Sarcasm" in prompt
        assert deps.statement in prompt
        assert deps.analysis in prompt
        assert deps.guidance in prompt
        assert "Return only the rewritten statement." in prompt

    def testUnknownClassificationFails(self, correction: Correction) -> None:
        deps = Deps(
            category="Generic",
            rowId=7,
            statement="statement",
            analysis="analysis",
            guidance="guidance",
        )

        with pytest.raises(ValueError, match="CO002"):
            correction.build("Other", deps)

    @pytest.mark.parametrize(
        ("statement", "analysis", "guidance"),
        [
            (" ", "analysis", "guidance"),
            ("statement", "", "guidance"),
            ("statement", "analysis", "\n\t"),
        ],
    )
    def testBlankInputFailsBeforePrediction(
        self,
        correction: Correction,
        monkeypatch: pytest.MonkeyPatch,
        statement: str,
        analysis: str,
        guidance: str,
    ) -> None:
        def unexpected(category: str, rowId: int) -> Prediction:
            pytest.fail("Blank input must fail before prediction")

        monkeypatch.setattr(correction.guard.boost, "predict", unexpected)

        with pytest.raises(ValueError, match="CO001"):
            correction.correct("Generic", 7, statement, analysis, guidance)

    @pytest.mark.parametrize(
        ("statement", "expected"),
        [
            (
                "the report that we discussed it need changes.",
                "The report we discussed needs changes.",
            ),
            ("The report needs changes.", "The report needs changes."),
        ],
    )
    def testNotSarcasmUsesModel(
        self,
        correction: Correction,
        monkeypatch: pytest.MonkeyPatch,
        statement: str,
        expected: str,
    ) -> None:
        def predict(category: str, rowId: int) -> Prediction:
            return Prediction(label="Not sarcasm", probability=0.2, fold=2)

        calls: list[str] = []

        def respond(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            request = messages[0]
            assert isinstance(request, ModelRequest)
            part = request.parts[0]
            assert isinstance(part, UserPromptPart)
            assert isinstance(part.content, str)
            calls.append(part.content)

            return ModelResponse(parts=[TextPart(expected)])

        monkeypatch.setattr(correction.guard.boost, "predict", predict)

        with correction.agent.override(model=FunctionModel(respond)):
            output = correction.correct(
                "Generic", 7, statement, "analysis", "guidance"
            )

        assert output == expected
        assert len(calls) == 1
        assert "Classification: Not sarcasm" in calls[0]
        assert statement in calls[0]
        assert "Improve clarity and fix grammar" in calls[0]

    @pytest.mark.parametrize(
        ("label", "probability", "code"),
        [
            ("Other", 0.5, "CO002"),
            ("Sarcasm", -0.1, "CO003"),
            ("Sarcasm", 1.1, "CO003"),
            ("Sarcasm", float("nan"), "CO003"),
            ("Sarcasm", float("inf"), "CO003"),
            ("Not sarcasm", -0.1, "CO003"),
        ],
    )
    def testInvalidPredictionFailsBeforeModelCall(
        self,
        correction: Correction,
        monkeypatch: pytest.MonkeyPatch,
        label: str,
        probability: float,
        code: str,
    ) -> None:
        def predict(category: str, rowId: int) -> Any:
            return SimpleNamespace(label=label, probability=probability, fold=2)

        monkeypatch.setattr(correction.guard.boost, "predict", predict)

        with pytest.raises(ValueError, match=code):
            correction.correct(
                "Generic", 7, "statement", "analysis", "guidance"
            )

    def testRewriteUsesContextAndPlainTextOutput(
        self, correction: Correction
    ) -> None:
        statement = "Wonderful, another delay."

        def respond(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            assert info.allow_text_output
            assert info.output_tools == []
            request = messages[0]
            assert isinstance(request, ModelRequest)
            part = request.parts[0]
            assert isinstance(part, UserPromptPart)
            assert isinstance(part.content, str)
            assert statement in part.content
            assert "Ironic praise" in part.content
            assert "State frustration directly." in part.content
            assert "Classification: Sarcasm" in part.content

            return ModelResponse(
                parts=[TextPart("I am frustrated by another delay.")]
            )

        with correction.agent.override(model=FunctionModel(respond)):
            output = correction.correct(
                "Generic",
                7,
                statement,
                "Ironic praise",
                "State frustration directly.",
            )

        assert output == "I am frustrated by another delay."

    def testRewriteIsNotNormalized(self, correction: Correction) -> None:
        expected = "The delay is frustrating.\nwe need an update."
        model = TestModel(call_tools=[], custom_output_text=expected)

        with correction.agent.override(model=model):
            output = correction.correct(
                "Generic",
                7,
                "Wonderful, another delay.",
                "analysis",
                "guidance",
            )

        assert output == expected

    @pytest.mark.parametrize(
        ("draft", "issue"),
        [
            (" \n\t", "empty"),
            ("Wonderful, another delay.", "unchanged"),
            ("the delay is frustrating.", "capital letter"),
            ("The delay is frustrating; update me.", "semicolon"),
            ("I am frustrated :( and want to leave.", "emoticon"),
            ("I enjoy the emoticonxbirthdaycake.", "emoticon"),
            ("This is frustrating!!!", "excessive punctuation"),
        ],
    )
    def testCorrectKeepsFirstDraftAndReportsIssue(
        self, correction: Correction, draft: str, issue: str
    ) -> None:
        statement = "Wonderful, another delay."
        calls = 0

        def respond(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            nonlocal calls
            calls += 1

            return ModelResponse(parts=[TextPart(draft)])

        with correction.agent.override(model=FunctionModel(respond)):
            output = correction.correct(
                "Generic", 7, statement, "analysis", "guidance"
            )

        feedback = correction.verify(output, statement, "Sarcasm")

        assert output == draft
        assert calls == 1
        assert feedback is not None
        assert issue in feedback

    def testPredictionFailurePropagates(
        self, correction: Correction, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fail(category: str, rowId: int) -> Prediction:
            raise ValueError("prediction failed")

        monkeypatch.setattr(correction.guard.boost, "predict", fail)

        with pytest.raises(ValueError, match="prediction failed"):
            correction.correct(
                "Generic", 7, "statement", "analysis", "guidance"
            )

    def testModelFailurePropagates(self, correction: Correction) -> None:
        def fail(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            raise ConnectionError("model unavailable")

        with (
            correction.agent.override(model=FunctionModel(fail)),
            pytest.raises(ConnectionError, match="model unavailable"),
        ):
            correction.correct(
                "Generic", 7, "statement", "analysis", "guidance"
            )
