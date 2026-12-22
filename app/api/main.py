from contextlib import asynccontextmanager

from fastapi import FastAPI
from loguru import logger

from app.api.routes import chat
from app.core.config import settings
from app.llm.base import LLMNotConfigured
from app.llm.factory import build_provider


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the provider once at startup and reuse its HTTP connection pool.
    app.state.provider = None
    try:
        app.state.provider = build_provider(settings)
        logger.info(f"Model provider ready: {app.state.provider.name}")
    except LLMNotConfigured as exc:
        app.state.provider_error = str(exc)
        logger.error(f"Model provider not configured: {exc}")
    yield
    close = getattr(app.state.provider, "aclose", None)
    if close:
        await close()


app = FastAPI(title="AI Systems Copilot API", version="1.0.0", lifespan=lifespan)
app.include_router(chat.router)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/config")
def read_config():
    """Shows which backend is active. Never returns the API key itself."""
    return {
        "env": settings.env,
        "model_provider": settings.model_provider,
        "has_openai_key": bool(settings.openai_api_key),
        "provider_ready": getattr(app.state, "provider", None) is not None,
    }
