import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from app.llm.base import Completion, Message


class FakeProvider:
    """Records what it was asked and returns a fixed answer, or raises an error."""

    name = "fake"

    def __init__(self, reply: str = "hello from fake", error: Exception | None = None):
        self.reply = reply
        self.error = error
        self.calls: list[list[Message]] = []

    async def complete(self, messages: list[Message]) -> Completion:
        self.calls.append(messages)
        if self.error:
            raise self.error
        return Completion(text=self.reply, model="fake-model", prompt_tokens=12, completion_tokens=4)


@pytest.fixture
def client():
    # Entering the context runs startup, which builds the default (mock) provider.
    with TestClient(app) as c:
        yield c


@pytest.fixture
def use_provider(client):
    """Swap in a provider for one test: use_provider(FakeProvider(...))."""
    original = app.state.provider

    def _set(provider):
        app.state.provider = provider
        return provider

    yield _set
    app.state.provider = original
