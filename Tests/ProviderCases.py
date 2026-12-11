"""Provider selection without inference or network access."""

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import httpx2
import pytest
from pydantic import SecretStr
from pydantic_ai import Agent, ToolFailed, models
from pydantic_ai.models.decision import DecisionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.providers.system_one import SystemOneProvider
from Tests.RankerCases import Responses

from Agents.Decider import Comparison, Decider, Drafts
from Agents.Explainer import Explainer
from Agents.Guidance import Guidance
from Agents.Ranker import Finding, Ranker
from Agents.Ranker import Request as RankRequest
from Provider import Client, ConnectionFailure, Name, Provider
from Session import Session
from Tools.Coach import Classification, Task


class ProviderCases:
    def make(
        self,
        name: str,
        task: Task = "Explainer",
        classification: Classification = "Sarcasm",
    ) -> tuple[Ranker, RankRequest] | tuple[Decider, Comparison]:
        statement = (
            "  What impressive precision: the tide clock displays noon "
            "at midnight.\n"
        )
        contracts = {
            "Explainer": Explainer.instructions,
            "Guidance": Guidance.instructions,
        }

        match name:
            case "Ranker":
                return Ranker(), RankRequest(
                    task=task,
                    classification=classification,
                    statement=statement,
                    contract=contracts[task],
                )
            case _:
                return Decider(), Comparison(
                    original=statement,
                    correction="The tide clock is inaccurate.",
                )

    @pytest.mark.parametrize("name", ["Ranker", "Decider"])
    @pytest.mark.parametrize("task", ["Explainer", "Guidance"])
    @pytest.mark.parametrize("classification", ["Sarcasm", "Not sarcasm"])
    def testNativeDecisionsProtocolWithoutModelOverride(
        self,
        name: str,
        monkeypatch: pytest.MonkeyPatch,
        task: Task,
        classification: Classification,
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "decision-test-key")
        monkeypatch.setenv("SYSTEM_ONE_API_KEY", "must-not-be-used")
        monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
        requests: list[httpx2.Request] = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            return Responses().respond(request)

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))

        def provide(model: SystemOneModel) -> httpx2.AsyncClient:
            return client

        monkeypatch.setattr(SystemOneModel, "client", property(provide))
        agent, request = self.make(name, task, classification)
        model = agent.provider.build()
        assert type(model) is SystemOneModel
        assert isinstance(model, DecisionModel)
        assert model.model_name == Provider.decisionModel
        assert agent.agent.model is None

        match agent:
            case Ranker():
                assert isinstance(request, RankRequest)
                result = asyncio.run(agent.rank(request))
                assert len(result.choices) == len(
                    agent.prepare(request).candidates
                )
                assert result.choices[0].probability > 0
            case Decider():
                assert isinstance(request, Comparison)
                assert asyncio.run(agent.decide(request)) is True

        asyncio.run(client.aclose())
        assert len(requests) == 1
        sent = requests[0]
        assert str(sent.url) == "https://openrouter.ai/api/v1/systemone"
        assert sent.headers["Authorization"] == "Bearer decision-test-key"
        payload = json.loads(sent.content)
        assert payload["model"] == Provider.decisionModel
        state = json.loads(payload["state"])
        assert "messages" not in payload
        assert "response_format" not in payload

        match agent:
            case Ranker():
                assert isinstance(request, RankRequest)
                assert state == {
                    "request": request.model_dump(exclude={"contract"})
                }
                assert len(sent.content) < 4_000
                assert len(payload["questions"]) == 1
                question = payload["questions"]["response"]
                framing = json.dumps(question["instructions"])
                Responses().check(framing)
                assert "DECISION SCOPE" in framing
                assert question["type"] == "choice"
                assert len(question["criteria"]) == len(
                    agent.prepare(request).candidates
                )

                for criterion in question["criteria"].values():
                    assert "sentence(s)" in criterion
                    assert "actions" in criterion
                    assert "minWords" not in criterion
            case Decider():
                assert isinstance(request, Comparison)
                assert state == request.model_dump()
                assert set(payload["questions"]) == {"correct"}
                question = payload["questions"]["correct"]
                assert question["type"] == "noul"
                assert question["instructions"]["background"] == (
                    Decider.instructions
                )

    @pytest.mark.parametrize(
        ("name", "correct", "present"),
        [
            ("Ranker", None, True),
            ("Ranker", None, False),
            ("Decider", True, False),
            ("Decider", False, False),
        ],
    )
    @pytest.mark.parametrize(
        ("remote", "envKey", "key"),
        [
            (None, "env-key", None),
            ("http://192.0.2.10:8080/gateway", "", None),
            ("http://192.0.2.10:8080/gateway", "env-key", None),
            ("http://192.0.2.10:8080/gateway", "env-key", "alternate-key"),
        ],
    )
    def testRankingAndVerdictEachUseOneNativeDecisionRequest(
        self,
        name: str,
        correct: bool | None,
        present: bool,
        remote: str | None,
        envKey: str,
        key: str | None,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
        monkeypatch.setenv("OPENROUTER_API_KEY", "public-key")
        monkeypatch.setenv("REMOTE_API_KEY", envKey)
        monkeypatch.setenv("SYSTEM_ONE_API_KEY", "ignored-system-one-key")
        config = Provider(
            remote=remote, remoteKey=SecretStr(key) if key is not None else None
        )
        Session().set(tmp_path / "session.db", config)
        requests: list[httpx2.Request] = []
        detected = {
            "Explainer.Q001",
            "Explainer.Q057",
            "Guidance.Q057",
            "Correction.Q081",
        }
        priorities = {
            "Explainer": {"Q057": 0.50, "Q082": 0.40, "Q001": 0.10},
            "Guidance": {"Q081": 0.80, "Q057": 0.20},
            "Correction": {"Q081": 0.75, "Q057": 0.25},
        }

        def respond(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            payload = Responses().respond(request).json()

            for label, answer in payload["answers"].items():
                match answer["type"], name:
                    case "choice", "Ranker":
                        stage, field = label.split(".")
                        assert field == "priority"
                        scores = priorities[stage]
                        choice = max(scores, key=lambda code: scores[code])
                        answer["choice"] = choice
                        answer["confidence"] = scores[choice]

                        for option in answer["probabilities"]:
                            answer["probabilities"][option] = scores.get(
                                option, 0.0
                            )
                    case "noul", "Ranker":
                        answer["noul"] = (
                            0.9 if present and label in detected else 0.1
                        )
                    case "noul", _:
                        assert label == "correct"
                        answer["noul"] = 0.9 if correct else 0.1
                    case _:
                        pytest.fail(f"Unexpected decision type for {label}")

            return httpx2.Response(200, json=payload)

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))

        def provide(provider: Provider) -> httpx2.AsyncClient:
            return client

        monkeypatch.setattr(Provider, "makeClient", provide)
        drafts = Drafts(
            classification=(
                "Not sarcasm" if name == "Ranker" and not present else "Sarcasm"
            ),
            statement="How wonderful, another delay.",
            drafts={
                "Explainer": "The praise expresses frustration.",
                "Guidance": "State the frustration directly.",
                "Correction": (
                    "I am frustrated by another delay."
                    if correct
                    else "I am pleased about another delay."
                ),
            },
        )
        comparison = Comparison(
            original=drafts.statement, correction=drafts.drafts["Correction"]
        )

        match name:
            case "Ranker":
                findings = asyncio.run(Ranker().review(drafts))
                expected = [
                    ("Explainer", "Q057", 0.50),
                    ("Explainer", "Q001", 0.10),
                    ("Guidance", "Q057", 0.20),
                    ("Correction", "Q081", 0.75),
                ]
                assert [
                    (item.stage, item.code, item.probability)
                    for item in findings
                ] == (expected if present else [])
            case _:
                assert asyncio.run(Decider().decide(comparison)) is correct

        assert client.is_closed
        assert len(requests) == 1
        endpoint = remote or "https://openrouter.ai/api"
        expectedKey = (key or envKey or None) if remote else "public-key"
        assert str(requests[0].url) == f"{endpoint}/v1/systemone"
        assert requests[0].headers.get("Authorization") == (
            f"Bearer {expectedKey}" if expectedKey is not None else None
        )
        payload = json.loads(requests[0].content)
        assert payload["model"] == Provider.decisionModel
        assert "messages" not in payload
        questions = payload["questions"]

        if name == "Decider":
            assert json.loads(payload["state"]) == comparison.model_dump()
            assert set(questions) == {"correct"}
            assert questions["correct"]["type"] == "noul"
            assert "faithful" in json.dumps(questions["correct"])
        else:
            assert json.loads(payload["state"]) == drafts.model_dump(
                exclude={"classification"}
            )
            options = Ranker().options
            assert len(questions) == 3 * (128 + 1)
            assert detected < set(questions)

            for stage in drafts.drafts:
                priority = questions[f"{stage}.priority"]
                assert priority["type"] == "choice"
                assert priority["criteria"] == options

                for code, question in options.items():
                    item = questions[f"{stage}.{code}"]
                    assert item["type"] == "noul"
                    assert item["instructions"]["question"] == question
                    assert item["instructions"]["context"] == [
                        f"{stage}: Evaluate only drafts.{stage}."
                    ]

    @pytest.mark.parametrize("chosen", ["0", "1", "2", "3", "4", "5"])
    def testNativeSelectionKeepsOnlyTheChosenPrefix(
        self, chosen: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "decision-test-key")
        monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
        ranker = Ranker()
        drafts = Drafts(
            classification="Not sarcasm",
            statement="The valve opens at 08:00 when pressure is below 3 bar.",
            drafts={
                "Explainer": "The pump always closes at 08:30.",
                "Guidance": "Keep the condition about pressure.",
                "Correction": "The valve opens in the morning.",
            },
        )
        findings: list[Finding] = []
        codes = ["Q009", "Q026", "Q031", "Q041", "Q045"]

        for index, code in enumerate(codes):
            findings.append(
                Finding(
                    stage="Explainer",
                    code=code,
                    probability=(5 - index) / 20,
                    question=ranker.options[code],
                )
            )

        findings.append(
            Finding(
                stage="Correction",
                code="Q041",
                probability=0.9,
                question=ranker.options["Q041"],
            )
        )
        review = AsyncMock(return_value=findings)
        monkeypatch.setattr(ranker, "review", review)
        requests: list[httpx2.Request] = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            body = Responses().respond(request).json()
            picks = {"Explainer": chosen, "Correction": "1"}

            for stage, answer in body["answers"].items():
                answer["choice"] = picks[stage]

            return httpx2.Response(200, json=body)

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))

        def provide(provider: Provider) -> httpx2.AsyncClient:
            return client

        monkeypatch.setattr(Provider, "makeClient", provide)

        if chosen == "5":
            with pytest.raises(ToolFailed, match="AS001"):
                asyncio.run(ranker.evaluate(drafts))
        else:
            report = asyncio.run(ranker.evaluate(drafts))
            count = int(chosen)
            retained = ranker.describe(findings[:count]) if count else []
            assert report == [
                f"Ranker: Explainer selected {count}.",
                *retained,
                "Ranker: Guidance selected 0.",
                "Ranker: Correction selected 1.",
                *ranker.describe(findings[-1:]),
            ]

        assert client.is_closed
        review.assert_awaited_once_with(drafts)
        assert len(requests) == 1
        assert requests[0].url.path == "/api/v1/systemone"
        payload = json.loads(requests[0].content)
        assert payload["model"] == Provider.decisionModel
        assert json.loads(payload["state"]) == {
            "statement": drafts.statement,
            "drafts": drafts.drafts,
            "candidates": {
                "Explainer": [item.model_dump() for item in findings[:4]],
                "Guidance": [],
                "Correction": [findings[-1].model_dump()],
            },
        }
        questions = payload["questions"]
        assert set(questions) == {"Explainer", "Correction"}

        for stage, question in questions.items():
            assert question["instructions"]["background"] == (
                ranker.selectionInstructions
            )
            assert question["instructions"]["question"] == (
                "How many consecutive issues from the start of "
                f"candidates.{stage} qualify for drafts.{stage}?"
            )

        assert questions["Explainer"]["type"] == "choice"
        assert set(questions["Explainer"]["criteria"]) == {
            "0",
            "1",
            "2",
            "3",
            "4",
        }
        assert questions["Correction"]["type"] == "choice"
        assert set(questions["Correction"]["criteria"]) == {"0", "1"}

    @pytest.mark.parametrize("name", ["Ranker", "Decider"])
    @pytest.mark.parametrize(
        "defect", ["Unauthorized", "Unavailable", "Missing", "Refusal", "Range"]
    )
    def testNativeBackendFailuresNeverBecomeNegativeDecisionsOrFallbacks(
        self, name: str, defect: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
        requests: list[httpx2.Request] = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            payload = Responses().respond(request).json()
            first = next(iter(payload["answers"]))

            match defect:
                case "Unauthorized":
                    return httpx2.Response(401, json={"error": "Denied"})
                case "Unavailable":
                    return httpx2.Response(404, json={"error": "Unavailable"})
                case "Missing":
                    payload["answers"].pop(first)
                case "Refusal":
                    payload["answers"][first] = {"type": "refusal"}
                case "Range":
                    answer = payload["answers"][first]

                    match answer["type"]:
                        case "choice":
                            answer["probabilities"][answer["choice"]] = 2
                        case "noul":
                            answer["noul"] = 2

            return httpx2.Response(200, json=payload)

        client = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))

        def provide(model: SystemOneModel) -> httpx2.AsyncClient:
            return client

        monkeypatch.setattr(SystemOneModel, "client", property(provide))
        agent, request = self.make(name)

        with pytest.raises(ToolFailed, match="AS001"):
            match agent:
                case Ranker():
                    assert isinstance(request, RankRequest)
                    asyncio.run(agent.rank(request))
                case Decider():
                    assert isinstance(request, Comparison)
                    asyncio.run(agent.decide(request))

        asyncio.run(client.aclose())
        assert len(requests) == 1
        payload = json.loads(requests[0].content)
        assert payload["model"] == Provider.decisionModel

    def testDefaultKeepsOpenRouter(self) -> None:
        provider = Provider()
        model = provider.build()

        assert provider.name == Name.OpenRouter
        assert isinstance(model, OpenRouterModel)
        assert model.model_name == "openai/gpt-oss-120b"
        assert provider.configure() == {
            "max_retries": 0,
            "openrouter_usage": {"include": True},
            "openrouter_provider": {"sort": "price"},
        }

    def testDecisionConnectionTimeoutClosesClient(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
        requests: list[httpx2.Request] = []

        def fail(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            raise httpx2.ConnectTimeout("No timely connection")

        client = Client(transport=httpx2.MockTransport(fail))

        def provide(provider: Provider) -> Client:
            return client

        monkeypatch.setattr(Provider, "makeClient", provide)
        drafts = Drafts(
            classification="Sarcasm",
            statement="How wonderful, another delay.",
            drafts={"Explainer": "The praise expresses frustration."},
        )

        with pytest.raises(ConnectionFailure, match="PR004"):
            asyncio.run(Ranker().review(drafts))

        assert len(requests) == 3
        assert client.is_closed

    def testTextProviderIdentifiesTheApp(self) -> None:
        model = Provider().build()
        provider = model.provider

        assert provider is not None
        assert provider.client.default_headers["X-Title"] == Provider.appTitle
        assert "HTTP-Referer" not in provider.client.default_headers

    @pytest.mark.parametrize(
        ("remote", "expected"),
        [
            ("http://192.0.2.10:8080", "http://192.0.2.10:8080/v1"),
            ("https://[2001:db8::1]/api/v1/", "https://[2001:db8::1]/api/v1"),
        ],
    )
    @pytest.mark.parametrize(
        ("envKey", "key"),
        [(None, None), ("env-key", None), ("env-key", "alternate-key")],
    )
    def testRemoteTextProviderUsesRemoteAuthentication(
        self,
        remote: str,
        expected: str,
        envKey: str | None,
        key: str | None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "ignored-public-key")
        monkeypatch.setenv("OPENAI_API_KEY", "ignored-openai-key")
        if envKey is None:
            monkeypatch.delenv("REMOTE_API_KEY", raising=False)
        else:
            monkeypatch.setenv("REMOTE_API_KEY", envKey)

        monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
        config = Provider(
            remote=remote, remoteKey=SecretStr(key) if key is not None else None
        )
        requests: list[httpx2.Request] = []

        def respond(request: httpx2.Request) -> httpx2.Response:
            requests.append(request)
            return httpx2.Response(
                200,
                json={
                    "id": "mock-completion",
                    "object": "chat.completion",
                    "model": Provider.defaultModel,
                    "created": 0,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "OK"},
                            "finish_reason": "stop",
                        }
                    ],
                },
            )

        async def run() -> None:
            transport = httpx2.MockTransport(respond)

            async with httpx2.AsyncClient(transport=transport) as client:

                def provide(provider: Provider) -> httpx2.AsyncClient:
                    return client

                monkeypatch.setattr(Provider, "makeClient", provide)
                model = config.build()

                assert type(model) is OpenAIChatModel
                assert model.model_name == Provider.defaultModel
                agent = Agent(model, model_settings=config.configure())
                assert (await agent.run("Test")).output == "OK"

        asyncio.run(run())
        assert len(requests) == 1
        assert str(requests[0].url) == f"{expected}/chat/completions"
        expectedKey = key or envKey
        assert requests[0].headers.get("Authorization") == (
            f"Bearer {expectedKey}" if expectedKey is not None else None
        )
        payload = json.loads(requests[0].content)
        assert payload["model"] == Provider.defaultModel
        assert "provider" not in payload
        assert "usage" not in payload
        assert config.configure() == {"max_retries": 0}

    def testDecisionProviderIdentifiesTheApp(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OPENROUTER_API_KEY", "decision-test-key")
        model = Provider(model=Provider.decisionModel).build()
        provider = model.provider

        assert provider is not None
        assert type(provider) is SystemOneProvider
        assert provider.client.headers["X-Title"] == Provider.appTitle

    def testExplicitModelIsPreserved(self) -> None:
        provider = Provider(model="Already/Served-Model")
        model = provider.build()

        assert isinstance(model, OpenRouterModel)
        assert model.model_name == "Already/Served-Model"
        assert provider.model == "Already/Served-Model"

    @pytest.mark.parametrize("agentType", [Explainer, Guidance])
    def testBothAgentsUseSessionProvider(
        self,
        tmp_path: Path,
        agentType: type[Explainer] | type[Guidance],
    ) -> None:
        provider = Provider(model="Already/Served-Model")
        Session().set(tmp_path / "session.db", provider)
        agent = agentType(tmp_path / "Input.db")
        model = agent.agent.model

        assert isinstance(model, OpenRouterModel)
        assert model.model_name == "Already/Served-Model"
        assert agent.settings == {
            "max_retries": 0,
            "openrouter_usage": {"include": True},
            "openrouter_provider": {"sort": "price"},
        }
        assert agent.agent.model_settings == agent.settings
