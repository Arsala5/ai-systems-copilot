"""Shared types for every model provider.

Routes only talk to the LLMProvider interface, so switching between OpenAI,
a local model or the mock is a config change, not a code change.
"""

from dataclasses import dataclass, field
from typing import Literal, Protocol

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: Role
    content: str


@dataclass(frozen=True)
class Completion:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    extra: dict = field(default_factory=dict)


class LLMError(Exception):
    """The model backend failed or returned something unusable."""


class LLMTimeout(LLMError):
    """The model backend did not answer in time."""


class LLMNotConfigured(LLMError):
    """The chosen provider is missing required settings, such as an API key."""


class LLMProvider(Protocol):
    name: str

    async def complete(self, messages: list[Message]) -> Completion: ...
