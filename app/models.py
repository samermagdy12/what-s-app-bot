from pydantic import BaseModel, Field


class IncomingMessage(BaseModel):
    message_id: str = Field(min_length=1, max_length=512)
    chat_id: str = Field(min_length=1, max_length=512)
    sender_id: str = Field(min_length=1, max_length=512)
    text: str = Field(max_length=10000)
    is_group: bool
    is_mentioned: bool = False
    is_reply_to_bot: bool = False
    sender_name: str = Field(default="", max_length=256)
