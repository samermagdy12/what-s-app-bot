import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings


class StubGemini:
    def __init__(self) -> None:
        self.histories: list[list[dict[str, str]]] = []

    async def generate(self, history: list[dict[str, str]], max_chars: int) -> str:
        self.histories.append(history)
        return "تمام يا صاحبي!"


class StubBridge:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    async def send(self, chat_id: str, text: str) -> None:
        self.sent.append((chat_id, text))


class WebhookTests(unittest.TestCase):
    def test_authenticated_message_is_replied_to_once(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = StubGemini()
            bridge = StubBridge()

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    payload = {
                        "message_id": "message-123",
                        "chat_id": "123@s.whatsapp.net",
                        "sender_id": "123@s.whatsapp.net",
                        "sender_name": "مينا",
                        "text": "عامل ايه؟",
                        "is_group": False,
                    }
                    denied = client.post(
                        "/webhooks/whatsapp",
                        json=payload,
                        headers={"X-Webhook-Token": "wrong"},
                    )
                    self.assertEqual(denied.status_code, 401)

                    headers = {"X-Webhook-Token": "webhook-secret"}
                    first = client.post("/webhooks/whatsapp", json=payload, headers=headers)
                    duplicate = client.post("/webhooks/whatsapp", json=payload, headers=headers)

            self.assertEqual(first.json(), {"status": "replied"})
            self.assertEqual(duplicate.json(), {"status": "duplicate"})
            self.assertEqual(
                gemini.histories[0],
                [{"role": "user", "content": "عامل ايه؟"}],
            )
            self.assertEqual(bridge.sent, [("123@s.whatsapp.net", "تمام يا صاحبي!")])


if __name__ == "__main__":
    unittest.main()
