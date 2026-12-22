import asyncio
import json

import httpx
import pytest

from app.llm.base import LLMError, LLMNotConfigured, LLMTimeout, Message
from app.llm.openai_compatible import OpenAICompatibleProvider

MESSAGES = [Message("system", "Be brief."), Message("user", "What is FastAPI?")]


def ok_body(text="A Python web framework.", model="test-model"):
    return {
        "model": model,
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 5},
    }


def make_provider(handler, **kwargs):
    return OpenAICompatibleProvider(
        name="test",
        base_url="https://llm.example/v1",
        model="test-model",
        api_key=kwargs.pop("api_key", "sk-test"),
        transport=httpx.MockTransport(handler),
        backoff_base_s=0,  # no real waiting in tests
        **kwargs,
    )


def run(provider):
    return asyncio.run(provider.complete(MESSAGES))


def test_sends_openai_format_and_parses_reply():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=ok_body())

    result = run(make_provider(handler))

    assert seen["url"] == "https://llm.example/v1/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "test-model"
    assert seen["body"]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What is FastAPI?"},
    ]
    assert result.text == "A Python web framework."
    assert (result.prompt_tokens, result.completion_tokens) == (9, 5)


def test_local_provider_sends_no_auth_header():
    seen = {}

    def handler(request):
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(200, json=ok_body())

    run(make_provider(handler, api_key=None))
    assert seen["auth"] is None


@pytest.mark.parametrize("status", [429, 500, 503])
def test_retries_temporary_errors_then_succeeds(status):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(status) if len(calls) < 3 else httpx.Response(200, json=ok_body("finally"))

    result = run(make_provider(handler, max_retries=2))
    assert result.text == "finally"
    assert len(calls) == 3


def test_gives_up_after_max_retries():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503)

    with pytest.raises(LLMError, match="HTTP 503"):
        run(make_provider(handler, max_retries=2))
    assert len(calls) == 3  # first try + 2 retries


def test_does_not_retry_client_errors():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(400, json={"error": "bad request"})

    with pytest.raises(LLMError, match="HTTP 400"):
        run(make_provider(handler, max_retries=2))
    assert len(calls) == 1


def test_bad_api_key_is_reported_as_not_configured():
    with pytest.raises(LLMNotConfigured):
        run(make_provider(lambda r: httpx.Response(401)))


def test_timeout_is_retried_then_reported():
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ReadTimeout("slow", request=request)

    with pytest.raises(LLMTimeout):
        run(make_provider(handler, max_retries=1))
    assert len(calls) == 2


def test_connection_failure_is_an_llm_error():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(LLMError, match="Could not reach"):
        run(make_provider(handler))


@pytest.mark.parametrize("body", [{}, {"choices": []}, {"choices": [{"message": {}}]}, "not json"])
def test_unexpected_response_shape_is_an_llm_error(body):
    def handler(request):
        if isinstance(body, str):
            return httpx.Response(200, text=body)
        return httpx.Response(200, json=body)

    with pytest.raises(LLMError, match="unexpected response"):
        run(make_provider(handler))
