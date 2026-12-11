"""Shared test setup: dummy API key and a clean Session per test."""

import os
from collections.abc import Generator

import pytest

from Provider import Provider
from Session import Session


@pytest.fixture(autouse=True)
def resetSession() -> Generator[None, None, None]:
    os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

    yield

    Session.path = None
    Session.provider = Provider()
