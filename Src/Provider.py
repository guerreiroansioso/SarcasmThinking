"""Shared Pydantic AI provider configuration."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from enum import StrEnum
from typing import Any, ClassVar, assert_never, override
from urllib.parse import urlsplit

import httpx2
from pydantic import BaseModel, SecretStr
from pydantic_ai.exceptions import UserError
from pydantic_ai.models import Model
from pydantic_ai.models.decision import DecisionModelSettings
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.models.openrouter import (
    OpenRouterModel,
    OpenRouterModelSettings,
)
from pydantic_ai.models.system_one import SystemOneModel
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider
from pydantic_ai.providers.system_one import SystemOneProvider
from pydantic_ai.settings import ModelSettings

from Errors import Errors


class Name(StrEnum):
    OpenRouter = "openrouter"


class ConnectionFailure(ConnectionError):
    """All connection attempts for a model request failed."""


class Client(httpx2.AsyncClient):
    @override
    async def send(
        self, request: httpx2.Request, **options: Any
    ) -> httpx2.Response:
        # Retry only failures before the request can reach the model.
        attempt = 1

        while True:
            try:
                return await super().send(request, **options)
            except (
                httpx2.ConnectError,
                httpx2.ConnectTimeout,
                httpx2.ProxyError,
            ):
                if attempt == 3:
                    await self.aclose()
                    Errors().fail("PR004", ConnectionFailure)

                attempt += 1


class Provider(BaseModel):
    defaultModel: ClassVar[str] = "openai/gpt-oss-120b"
    decisionModel: ClassVar[str] = "perplexity/pplx-decider-v1.3:free"
    appTitle: ClassVar[str] = "SarcasmThinking"

    name: Name = Name.OpenRouter
    model: str = defaultModel
    remote: str | None = None
    remoteKey: SecretStr | None = None

    def connect(self) -> tuple[str, str | None] | None:
        if self.remote is None:
            return None

        try:
            parts = urlsplit(self.remote)
            port = parts.port
        except ValueError:
            Errors().fail("PR002", UserError)

        if (
            parts.scheme not in ["http", "https"]
            or not parts.hostname
            or port == 0
            or parts.username is not None
            or any(char.isspace() for char in self.remote)
            or not self.remote.isprintable()
            or any(char in self.remote for char in ["?", "#", "\\"])
        ):
            Errors().fail("PR002", UserError)

        url = self.remote.rstrip("/")

        if not parts.path.rstrip("/").endswith("/v1"):
            url += "/v1"

        key = (
            self.remoteKey.get_secret_value()
            if self.remoteKey is not None
            else os.getenv("REMOTE_API_KEY") or None
        )

        if key is not None and (
            not key or any(not "!" <= c <= "~" for c in key)
        ):
            Errors().fail("PR003", UserError)

        return url, key

    def makeClient(self) -> httpx2.AsyncClient:
        return Client(
            timeout=httpx2.Timeout(600, connect=5),
            limits=httpx2.Limits(
                max_connections=1000,
                max_keepalive_connections=100,
            ),
            headers={"X-Title": self.appTitle},
        )

    def detect(self, error: BaseException) -> ConnectionFailure | None:
        current: BaseException | None = error

        while current is not None:
            if isinstance(current, ConnectionFailure):
                return current

            current = current.__cause__ or current.__context__

        return None

    async def stripAuth(self, request: httpx2.Request) -> None:
        request.headers.pop("Authorization", None)

    def authenticate(self, client: httpx2.AsyncClient, key: str | None) -> str:
        if key is not None:
            return key

        # An explicit placeholder stops the SDKs from loading environment keys.
        # Remove its Authorization header before an unauthenticated request.
        client.event_hooks["request"].append(self.stripAuth)
        return "unused"

    def build(self) -> Model:
        remote = self.connect()

        match self.name:
            case Name.OpenRouter if self.model == self.decisionModel:
                url, key = remote or (
                    "https://openrouter.ai/api",
                    os.getenv("OPENROUTER_API_KEY"),
                )

                if remote is None and not key:
                    Errors().fail("PR001", UserError)

                client = self.makeClient()

                if remote is not None:
                    key = self.authenticate(client, key)

                return SystemOneModel(
                    self.model,
                    provider=SystemOneProvider(
                        base_url=url,
                        api_key=key,
                        http_client=client,
                    ),
                )
            case Name.OpenRouter if remote is not None:
                url, key = remote
                client = self.makeClient()

                return OpenAIChatModel(
                    self.model,
                    provider=OpenAICompatibleProvider(
                        "remote",
                        base_url=url,
                        api_key=self.authenticate(client, key),
                        http_client=client,
                    ),
                )
            case Name.OpenRouter:
                return OpenRouterModel(
                    self.model,
                    provider=OpenRouterProvider(
                        app_title=self.appTitle, http_client=self.makeClient()
                    ),
                )
            case _:
                assert_never(self.name)

    def configure(self) -> ModelSettings:
        match self.name:
            case Name.OpenRouter if self.model == self.decisionModel:
                return DecisionModelSettings()
            case Name.OpenRouter if self.remote is not None:
                return OpenAIChatModelSettings(max_retries=0)
            case Name.OpenRouter:
                return OpenRouterModelSettings(
                    max_retries=0,
                    openrouter_usage={"include": True},
                    openrouter_provider={},
                )
            case _:
                assert_never(self.name)

    @asynccontextmanager
    async def open(self) -> AsyncIterator[Model]:
        model = self.build()
        provider = model.provider

        if isinstance(provider, SystemOneProvider):
            async with provider.client:
                yield model
        else:
            yield model
