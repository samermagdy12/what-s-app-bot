import httpx

from app.config import Settings


class WhatsAppBridge:
    def __init__(self, settings: Settings) -> None:
        self.url = settings.bridge_url.rstrip("/")
        self.token = settings.bridge_token

    async def send(self, chat_id: str, text: str) -> None:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.post(
                f"{self.url}/send",
                headers={"X-Bridge-Token": self.token},
                json={"chat_id": chat_id, "text": text},
            )
            response.raise_for_status()
