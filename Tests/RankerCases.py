"""Decision ranking without HTTP."""

import asyncio
import json
from typing import Any, ClassVar
from unittest.mock import AsyncMock

import httpx2
import pytest
from pydantic_ai import ModelRetry, ToolFailed, models
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ToolCallPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel

from Agents.Decider import Drafts
from Agents.Explainer import Explainer
from Agents.Guidance import Guidance
from Agents.Ranker import Context, Distribution, Ranker, Ranking, Request
from Provider import Name
from Tools.Coach import Classification, Task


class Responses:
    def check(self, instructions: str) -> None:
        directives = [
            "OUTPUT CHECKLIST",
            "Do not include a final explanation",
            "No free-form response",
            "Do not try to generate evidence",
            "Return a",
            "Answer yes",
            "Cite the wording",
            "Do not write or implement",
        ]

        for directive in directives:
            assert directive not in instructions

        assert "The Decisions API" not in instructions
        assert "The application" not in instructions
        assert "JSON" not in instructions
        assert "Pydantic AI" not in instructions

    def read(self, messages: list[ModelMessage]) -> str:
        for message in messages:
            if isinstance(message, ModelRequest):
                for part in message.parts:
                    if isinstance(part, UserPromptPart):
                        assert isinstance(part.content, str)
                        return part.content

        pytest.fail("Expected a compact request supplied through Pydantic AI")

    def load(self, messages: list[ModelMessage]) -> dict[str, Any]:
        payload = json.loads(self.read(messages))
        assert set(payload) == {"request"}
        assert "contract" not in payload["request"]
        payload["request"]["contract"] = "Local test context only."
        return payload["request"]

    def prepare(self, messages: list[ModelMessage]) -> Context:
        return Ranker().prepare(Request.model_validate(self.load(messages)))

    def distribute(self, context: Context) -> Distribution:
        weights: dict[str, float] = {}
        total = sum(range(1, len(context.candidates) + 1))

        for index, candidate in enumerate(context.candidates):
            weights[candidate.id] = (len(context.candidates) - index) / total

        return Distribution(response=weights)

    def order(self, context: Context) -> Ranking:
        return Ranker().order(context, self.distribute(context))

    def rank(
        self, messages: list[ModelMessage], info: AgentInfo
    ) -> ModelResponse:
        context = self.prepare(messages)
        assert not info.model_settings
        assert not info.function_tools
        assert len(info.output_tools) == 1
        assert info.instructions is not None
        assert "FORMAT RUBRIC" in info.instructions
        self.check(info.instructions)
        output = self.order(context)

        return ModelResponse(
            parts=[
                ToolCallPart(
                    info.output_tools[0].name,
                    {"response": output.choices[0].id},
                )
            ],
            provider_details={
                "probabilities": self.distribute(context).model_dump()
            },
        )

    def respond(self, request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content)
        answers: dict[str, object] = {}

        for name, question in payload["questions"].items():
            match question["type"]:
                case "choice":
                    options = list(question["criteria"])
                    total = sum(range(1, len(options) + 1))
                    probabilities: dict[str, float] = {}

                    for index, option in enumerate(options):
                        probabilities[option] = (len(options) - index) / total

                    answers[name] = {
                        "type": "choice",
                        "choice": options[0],
                        "confidence": probabilities[options[0]],
                        "probabilities": probabilities,
                    }
                case "noul":
                    answers[name] = {
                        "type": "noul",
                        "noul": 0.9,
                    }
                case _:
                    pytest.fail("Unexpected native Decisions question type")

        return httpx2.Response(
            200,
            json={
                "model": payload["model"],
                "answers": answers,
                "usage": {"input_tokens": 123, "output_tokens": 0},
            },
        )


class RankerCases:
    statement: ClassVar[str] = (
        "What impressive precision: the tide clock displays noon at midnight."
    )

    @pytest.fixture(autouse=True)
    def block(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", False)

    def make(
        self,
        task: Task = "Explainer",
        classification: Classification = "Sarcasm",
    ) -> Request:
        return Request(
            task=task,
            classification=classification,
            statement=self.statement,
            contract=(
                Explainer.instructions
                if task == "Explainer"
                else Guidance.instructions
            ),
        )

    def testSharedCatalogueHasExactly128DistinctQuestions(self) -> None:
        ranker = Ranker()
        assert len(ranker.options) == 128
        assert list(ranker.options) == [f"Q{i:03}" for i in range(1, 129)]
        assert len(set(ranker.options.values())) == 128
        forbidden = ["-", ";", "–", "—", "<<", ">>", "«", "»"]
        openings: set[str] = set()

        for question in ranker.options.values():
            assert question.endswith("?")
            assert not question.startswith("A saída")
            openings.add(question.split()[0])

            for mark in forbidden:
                assert mark not in question

        assert len(openings) >= 20

    def testPartialReviewOnlyBuildsFieldsForProvidedDrafts(self) -> None:
        ranker = Ranker()
        schema = ranker.frame(["Guidance", "Correction"]).model_json_schema()
        fields = schema["$defs"]["DraftAssessment"]["properties"]
        assert set(schema["properties"]) == {"Guidance", "Correction"}
        assert set(fields) == ranker.options.keys() | {"priority"}

    def testReviewWithoutDraftsHasNoFindingsOrModelCall(self) -> None:
        ranker = Ranker()
        drafts = Drafts(
            classification="Sarcasm", statement=self.statement, drafts={}
        )

        assert asyncio.run(ranker.review(drafts)) == []
        assert ranker.describe([]) == ["Ranker: No problems identified."]

    def testNoFindingsSelectsZeroWithoutModelCall(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ranker = Ranker()
        drafts = Drafts(
            classification="Sarcasm",
            statement=self.statement,
            drafts={"Guidance": "State that the tide clock is inaccurate."},
        )
        monkeypatch.setattr(ranker, "review", AsyncMock(return_value=[]))
        run = AsyncMock(side_effect=AssertionError("No selection needed"))
        monkeypatch.setattr(ranker.selector, "run", run)

        assert asyncio.run(ranker.evaluate(drafts)) == [
            "Ranker: Guidance selected 0."
        ]
        run.assert_not_awaited()

    @pytest.mark.parametrize("complete", [True, False])
    def testReviewKeepsCatalogueTiesAndRequiresAllProbabilities(
        self, complete: bool
    ) -> None:
        ranker = Ranker()
        answers: dict[str, bool | str] = {}
        probabilities: dict[str, float] = {}

        for code in ranker.options:
            answers[code] = code in {"Q001", "Q057"}
            probabilities[code] = 0.5 if answers[code] else 0.0

        if not complete:
            del probabilities["Q128"]
            with pytest.raises(ModelRetry, match="RA002"):
                ranker.assess(
                    "Explainer", answers, Distribution(response=probabilities)
                )
            return

        findings = ranker.assess(
            "Explainer", answers, Distribution(response=probabilities)
        )
        assert [item.code for item in findings] == ["Q001", "Q057"]

    def testExactModelAndDeferredConfiguration(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
        ranker = Ranker()

        assert ranker.agent.model is None
        assert ranker.provider.name == Name.OpenRouter
        assert ranker.provider.model == Ranker.model
        assert ranker.agent.model_settings == ranker.settings
        assert ranker.capability.toolsets == (ranker.toolset,)

    def testCompactCriteriaWithoutResponseDirections(self) -> None:
        Responses().check(Ranker.instructions)
        sections = [
            "DECISION SCOPE",
            "FORMAT RUBRIC",
            "20-40",
            "30-55",
            "2 preservation actions",
            "not commands",
            "No style is universally best",
        ]

        for section in sections:
            assert section in Ranker.instructions

        assert len(Ranker.instructions.split()) <= 150
        assert "CALIBRATION EXAMPLES" not in Ranker.instructions

    @pytest.mark.parametrize("task", ["Explainer", "Guidance"])
    @pytest.mark.parametrize("classification", ["Sarcasm", "Not sarcasm"])
    def testStructuredRankingThroughPydanticAI(
        self, task: Task, classification: Classification
    ) -> None:
        ranker = Ranker()
        request = self.make(task, classification)

        with ranker.agent.override(model=FunctionModel(Responses().rank)):
            result = asyncio.run(ranker.rank(request))

        context = ranker.prepare(request)
        assert result == Responses().order(context)
        assert context.inspection.original == request.statement

    @pytest.mark.parametrize(
        "defect", ["Missing", "Duplicate", "Unknown", "Rank", "Score"]
    )
    def testRejectsMalformedRankingSchema(self, defect: str) -> None:
        ranker = Ranker()
        context = ranker.prepare(self.make())
        output = Responses().order(context)

        match defect:
            case "Missing":
                output.choices.pop()
            case "Duplicate":
                output.choices[1].id = output.choices[0].id
            case "Unknown":
                output.choices[0].id = "InventedFormat"
            case "Rank":
                output.choices[0].rank = 2
            case "Score":
                output.choices[1].score = 100

        with pytest.raises(ModelRetry, match="RA001"):
            ranker.verify(context, output)

    def testUnavailableModelIsExplicitWithoutReplacement(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ranker = Ranker()
        mocked = AsyncMock(
            side_effect=ModelHTTPError(
                status_code=404, model_name=Ranker.model, body="Unavailable"
            )
        )
        monkeypatch.setattr(ranker.agent, "run", mocked)

        with pytest.raises(ToolFailed, match="AS001") as caught:
            asyncio.run(ranker.rank(self.make()))

        assert "No replacement model was used" in str(caught.value)
        assert mocked.await_count == 1

    def testInvalidDecisionIsNotRetried(self) -> None:
        ranker = Ranker()
        calls = 0

        def respond(
            messages: list[ModelMessage], info: AgentInfo
        ) -> ModelResponse:
            nonlocal calls
            calls += 1
            context = Responses().prepare(messages)
            output = Responses().order(context)
            output.choices[0].id = "InventedFormat"

            return ModelResponse(
                parts=[
                    ToolCallPart(
                        info.output_tools[0].name,
                        {"response": output.choices[0].id},
                    )
                ],
                provider_details={
                    "probabilities": (
                        Responses().distribute(context).model_dump()
                    )
                },
            )

        with (
            ranker.agent.override(model=FunctionModel(respond)),
            pytest.raises(ToolFailed, match="AS001"),
        ):
            asyncio.run(ranker.rank(self.make()))

        assert calls == 1
