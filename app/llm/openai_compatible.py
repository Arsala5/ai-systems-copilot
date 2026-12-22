"""Client for any server that speaks the OpenAI chat completions format.

OpenAI itself and local servers such as Ollama both expose
POST {base_url}/chat/completions, so one small client covers both.
"""

import asyncio
import random

import httpx
from loguru import logger

from app.llm.base import Completion, LLMError, LLMNotConfigured, LLMTimeout, Message

# Status codes worth retrying: rate limited, or the server had a temporary problem.
RETRYABLE = {429, 500, 502, 503, 504}


class OpenAICompatibleProvider:
    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        model: str,
        api_key: str | None = None,
        timeout_s: float = 30.0,
        max_retries: int = 2,
        temperature: float = 0.3,
        transport: httpx.AsyncBaseTransport | None = None,
        backoff_base_s: float = 0.5,
    ):
        if not base_url or not model:
            raise LLMNotConfigured(f"{name}: base_url and model are required")
        self.name = name
        self.model = model
        self.max_retries = max_retries
        self.temperature = temperature
        self.backoff_base_s = backoff_base_s
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers=headers,
            timeout=timeout_s,
            transport=transport,  # tests pass a fake transport here
        )

    async def complete(self, messages: list[Message]) -> Completion:
        payload = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": self.temperature,
        }

        for attempt in range(self.max_retries + 1):
            try:
                response = await self._client.post("/chat/completions", json=payload)
            except httpx.TimeoutException as exc:
                if attempt < self.max_retries:
                    await self._wait(attempt, "timeout")
                    continue
                raise LLMTimeout(f"{self.name} did not respond in time") from exc
            except httpx.HTTPError as exc:
                raise LLMError(f"Could not reach {self.name}: {exc}") from exc

            if response.status_code in RETRYABLE and attempt < self.max_retries:
                await self._wait(attempt, f"HTTP {response.status_code}")
                continue
            if response.status_code == 401:
                raise LLMNotConfigured(f"{self.name} rejected the API key")
            if response.status_code >= 400:
                raise LLMError(f"{self.name} returned HTTP {response.status_code}")
            return self._parse(response)

        raise LLMError(f"{self.name} failed after {self.max_retries + 1} attempts")  # pragma: no cover

    def _parse(self, response: httpx.Response) -> Completion:
        try:
            body = response.json()
            text = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"{self.name} returned an unexpected response") from exc
        usage = body.get("usage") or {}
        return Completion(
            text=(text or "").strip(),
            model=body.get("model", self.model),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
        )

    async def _wait(self, attempt: int, reason: str) -> None:
        # Exponential backoff with a little jitter so retries don't line up.
        delay = self.backoff_base_s * (2**attempt) * (1 + random.random() * 0.2)
        logger.warning(f"{self.name}: {reason}, retrying in {delay:.2f}s (attempt {attempt + 1})")
        await asyncio.sleep(delay)

    async def aclose(self) -> None:
        await self._client.aclose()
