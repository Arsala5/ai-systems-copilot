from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """App settings, read from environment variables or a .env file."""

    env: str = "dev"

    # Which model backend answers /chat:
    #   "mock"   - no network, echoes the message (default, needs no key)
    #   "openai" - OpenAI's hosted API
    #   "local"  - any OpenAI-compatible local server, e.g. Ollama
    model_provider: Literal["mock", "openai", "local"] = "mock"

    openai_api_key: str | None = None
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-4o-mini"

    local_base_url: str = "http://localhost:11434/v1"
    local_model: str = "llama3.2"

    system_prompt: str = "You are a concise, helpful assistant for software engineers."
    request_timeout_s: float = 30.0
    max_retries: int = 2
    temperature: float = 0.3

    model_config = SettingsConfigDict(env_file=".env", case_sensitive=False, extra="ignore")


settings = Settings()
