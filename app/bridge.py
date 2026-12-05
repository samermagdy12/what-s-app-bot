import httpx

from app.config import Settings


class WhatsAppBridge:
    def __init__(self, settings: Settings) -> None:
        self.url = settings.bridge_url.rstrip("/")
        self.token = settings.bridge_token

    async def send(
        self,
        chat_id: str,
        text: str,
        reply_to_message_id: str | None = None,
    ) -> None:
        payload = {"chat_id": chat_id, "text": text}
        if reply_to_message_id is not None:
            payload["reply_to_message_id"] = reply_to_message_id
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{self.url}/send",
                headers={"X-Bridge-Token": self.token},
                json=payload,
            )
            response.raise_for_status()

    async def start_presence(self, chat_id: str) -> None:
        await self._presence_request("start", chat_id)

    async def stop_presence(self, chat_id: str) -> None:
        await self._presence_request("stop", chat_id)

    async def _presence_request(self, action: str, chat_id: str) -> None:
        async with httpx.AsyncClient(timeout=2) as client:
            response = await client.post(
                f"{self.url}/presence/{action}",
                headers={"X-Bridge-Token": self.token},
                json={"chat_id": chat_id},
            )
            response.raise_for_status()
