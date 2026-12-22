import asyncio

import pytest

from app.core.config import Settings
from app.llm.base import LLMNotConfigured, Message
from app.llm.factory import build_provider
from app.llm.mock import MockProvider
from app.llm.openai_compatible import OpenAICompatibleProvider


def settings(**overrides) -> Settings:
    # _env_file=None keeps a developer's local .env from leaking into tests.
    return Settings(_env_file=None, **overrides)


def test_mock_is_the_default():
    assert isinstance(build_provider(settings()), MockProvider)


def test_openai_requires_a_key():
    with pytest.raises(LLMNotConfigured, match="OPENAI_API_KEY"):
        build_provider(settings(model_provider="openai"))


def test_openai_provider_uses_openai_settings():
    p = build_provider(settings(model_provider="openai", openai_api_key="sk-x", openai_model="m1"))
    assert isinstance(p, OpenAICompatibleProvider)
    assert (p.name, p.model) == ("openai", "m1")


def test_local_provider_needs_no_key():
    p = build_provider(settings(model_provider="local", local_model="llama3.2"))
    assert (p.name, p.model) == ("local", "llama3.2")


def test_unknown_provider_is_rejected_by_settings():
    with pytest.raises(ValueError):
        settings(model_provider="something-else")


def test_mock_provider_echoes_last_user_message():
    result = asyncio.run(
        MockProvider().complete([Message("system", "s"), Message("user", "first"), Message("user", "second")])
    )
    assert result.text == "[mock] You said: second"
    assert result.extra["turns"] == 2
