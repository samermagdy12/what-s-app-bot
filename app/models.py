from typing import Literal

from pydantic import BaseModel, Field


class QuotedMessage(BaseModel):
    stanza_id: str = Field(default="", max_length=512)
    sender_jid: str | None = Field(default=None, max_length=512)
    sender_lid: str | None = Field(default=None, max_length=512)
    username: str | None = Field(default=None, max_length=128)
    text: str | None = Field(default=None, max_length=1000)
    media_type: Literal[
        "text",
        "image",
        "video",
        "audio",
        "sticker",
        "document",
        "other",
    ] = "other"


class IncomingMessage(BaseModel):
    message_id: str = Field(min_length=1, max_length=512)
    chat_id: str = Field(min_length=1, max_length=512)
    sender_id: str = Field(min_length=1, max_length=512)
    text: str = Field(max_length=10000)
    is_group: bool
    is_mentioned: bool = False
    is_reply_to_bot: bool = False
    sender_name: str = Field(default="", max_length=256)
    sender_jid: str = Field(default="", max_length=512)
    sender_lid: str = Field(default="", max_length=512)
    mentioned_jids: list[str] = Field(default_factory=list, max_length=100)
    bot_jids: list[str] = Field(default_factory=list, max_length=10)
    sender_ids: list[str] = Field(default_factory=list, max_length=10)
    quoted_participant: str = Field(default="", max_length=512)
    quoted_sender_jid: str = Field(default="", max_length=512)
    quoted_sender_lid: str = Field(default="", max_length=512)
    quoted_message_id: str = Field(default="", max_length=512)
    quoted: QuotedMessage | None = None
    sticker_base64: str | None = Field(default=None, max_length=409600)
    sticker_mime_type: str = Field(default="image/webp", max_length=64)
    sticker_is_animated: bool = False
