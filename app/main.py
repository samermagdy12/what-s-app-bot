import hmac
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI, Header, HTTPException

from app.bridge import WhatsAppBridge
from app.config import Settings, get_settings
from app.database import MessageStore
from app.gemini import GeminiClient
from app.models import IncomingMessage
from app.policy import should_reply

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    config = settings or get_settings()
    store = MessageStore(config.database_path)
    gemini = GeminiClient(config)
    bridge = WhatsAppBridge(config)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if not config.webhook_token or not config.bridge_token:
            raise RuntimeError("WEBHOOK_TOKEN and BRIDGE_TOKEN must be configured")
        if not config.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY must be configured")
        yield

    application = FastAPI(title="Egyptian Arabic WhatsApp Bot", lifespan=lifespan)
    application.state.store = store

    @application.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/webhooks/whatsapp")
    async def receive_message(
        message: IncomingMessage,
        x_webhook_token: str = Header(alias="X-Webhook-Token"),
    ) -> dict[str, str]:
        if not hmac.compare_digest(x_webhook_token, config.webhook_token):
            raise HTTPException(status_code=401, detail="Invalid webhook token")

        payload = message.model_dump()
        inserted = store.save_incoming(payload)
        if not inserted and store.is_processed(message.message_id):
            return {"status": "duplicate"}

        if not should_reply(
            message.text,
            is_group=message.is_group,
            is_mentioned=message.is_mentioned,
            is_reply_to_bot=message.is_reply_to_bot,
            bot_name=config.bot_name,
        ):
            store.mark_processed(message.message_id)
            return {"status": "ignored"}

        history = store.history(
            message.chat_id,
            message.is_group,
            config.history_limit + 1,
            pending_message_id=message.message_id,
        )
        try:
            answer = await gemini.generate(history, config.max_response_chars)
            await bridge.send(message.chat_id, answer)
        except (httpx.HTTPError, RuntimeError, ValueError) as exc:
            logger.exception(
                "Message processing failed (message_id=%s, group=%s)",
                message.message_id,
                message.is_group,
            )
            raise HTTPException(status_code=502, detail="Message processing failed") from exc

        store.add_assistant_message(message.chat_id, message.is_group, answer)
        store.mark_processed(message.message_id)
        logger.info(
            "Replied (message_id=%s, group=%s)", message.message_id, message.is_group
        )
        return {"status": "replied"}

    return application


app = create_app()
