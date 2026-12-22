import time
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from loguru import logger
from pydantic import BaseModel, Field

from app.core.config import settings
from app.llm.base import LLMError, LLMNotConfigured, LLMProvider, LLMTimeout, Message

router = APIRouter(prefix="/chat", tags=["chat"])


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=20)
    system_prompt: str | None = Field(default=None, max_length=2000)


class Usage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


class ChatResponse(BaseModel):
    reply: str
    provider: str
    model: str
    latency_ms: int
    usage: Usage


def get_provider(request: Request) -> LLMProvider:
    provider = getattr(request.app.state, "provider", None)
    if provider is None:
        reason = getattr(request.app.state, "provider_error", "No model provider configured")
        raise HTTPException(status_code=503, detail=reason)
    return provider


@router.post("", response_model=ChatResponse)
async def chat(payload: ChatRequest, provider: Annotated[LLMProvider, Depends(get_provider)]) -> ChatResponse:
    message = payload.message.strip()
    if not message:
        raise HTTPException(status_code=422, detail="message must not be blank")

    messages = [Message("system", payload.system_prompt or settings.system_prompt)]
    messages += [Message(t.role, t.content) for t in payload.history]
    messages.append(Message("user", message))

    started = time.perf_counter()
    try:
        completion = await provider.complete(messages)
    except LLMTimeout as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except LLMNotConfigured as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    latency_ms = round((time.perf_counter() - started) * 1000)

    logger.info(f"chat provider={provider.name} model={completion.model} latency_ms={latency_ms}")
    return ChatResponse(
        reply=completion.text,
        provider=provider.name,
        model=completion.model,
        latency_ms=latency_ms,
        usage=Usage(prompt_tokens=completion.prompt_tokens, completion_tokens=completion.completion_tokens),
    )
