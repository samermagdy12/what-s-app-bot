from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_timeout_seconds: float = Field(default=60, gt=0)
    gemini_thinking_budget: int | None = Field(default=None, ge=0)
    enable_typing_indicator: bool = True
    quote_replies: Literal["groups", "all", "off"] = "all"
    active_conversation_minutes: int = Field(default=10, ge=1)
    group_max_replies: int = Field(default=0, ge=0)
    group_window_minutes: int = Field(default=10, ge=1)
    active_window_seconds: int = Field(default=180, ge=1)
    group_cooldown_seconds: int = Field(default=120, ge=0)
    auto_reply_window_seconds: int = Field(default=3600, ge=1)
    auto_reply_min_message_chars: int = Field(default=15, ge=1)
    auto_reply_history_limit: int = Field(default=10, ge=1)
    max_auto_replies_per_hour: int = Field(default=6, ge=1)
    auto_reply_probability: float = Field(default=0.25, ge=0, le=1)
    punct_strip_probability: float = Field(default=0.7, ge=0, le=1)
    mute_default_minutes: int = Field(default=0, ge=0)
    group_ai_intent_check: bool = True
    history_token_budget: int = Field(default=6000, ge=1)
    group_history_token_budget: int = Field(default=4000, ge=1)
    summary_trigger_messages: int = Field(default=20, ge=1)
    summary_model: str = "gemini-3.5-flash-lite"
    fact_extract_every_n_messages: int = Field(default=15, ge=1)
    group_ignored_fillers: str = "ههه,تمام,اوك,اوكي,ok"
    owner_numbers: str = ""
    allow_whoami: bool = False
    webhook_token: str = ""
    bridge_token: str = ""
    bridge_url: str = "http://127.0.0.1:3001"
    database_path: str = "data/whatsapp_bot.db"
    bot_name: str = "جمبلياص"
    max_response_chars: int = 1800
    host: str = "127.0.0.1"
    port: int = 8000

    @field_validator("gemini_thinking_budget", mode="before")
    @classmethod
    def empty_thinking_budget_means_default(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return None
        return value

    @field_validator("group_max_replies", mode="before")
    @classmethod
    def empty_group_reply_limit_means_disabled(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return 0
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
