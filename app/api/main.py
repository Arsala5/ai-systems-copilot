from fastapi import FastAPI
from loguru import logger
from app.core.config import settings
from app.api.routes import chat   # ← import the router

app = FastAPI(title="AI Systems Copilot API", version="0.1.0")

# Register the chat router
app.include_router(chat.router)

@app.get("/health")
def health():
    logger.info("Health check hit")
    return {"status": "ok"}

@app.get("/config")
def read_config():
    return {
        "env": settings.env,
        "model_provider": settings.model_provider,
        "has_openai_key": bool(settings.openai_api_key),
    }
