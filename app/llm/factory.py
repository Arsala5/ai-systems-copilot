from app.core.config import Settings
from app.llm.base import LLMNotConfigured, LLMProvider
from app.llm.mock import MockProvider
from app.llm.openai_compatible import OpenAICompatibleProvider


def build_provider(settings: Settings) -> LLMProvider:
    """Create the provider named in settings.model_provider."""
    common = dict(
        timeout_s=settings.request_timeout_s,
        max_retries=settings.max_retries,
        temperature=settings.temperature,
    )
    if settings.model_provider == "mock":
        return MockProvider()
    if settings.model_provider == "openai":
        if not settings.openai_api_key:
            raise LLMNotConfigured("MODEL_PROVIDER=openai needs OPENAI_API_KEY")
        return OpenAICompatibleProvider(
            name="openai",
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            **common,
        )
    if settings.model_provider == "local":
        return OpenAICompatibleProvider(
            name="local",
            base_url=settings.local_base_url,
            model=settings.local_model,
            **common,
        )
    raise LLMNotConfigured(f"Unknown model provider: {settings.model_provider}")  # pragma: no cover
