from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-hydrogen"
    webhook_token: str = ""
    bridge_token: str = ""
    bridge_url: str = "http://127.0.0.1:3001"
    database_path: str = "data/whatsapp_bot.db"
    bot_name: str = "بوت"
    history_limit: int = 20
    max_response_chars: int = 1800
    host: str = "127.0.0.1"
    port: int = 8000


@lru_cache
def get_settings() -> Settings:
    return Settings()
