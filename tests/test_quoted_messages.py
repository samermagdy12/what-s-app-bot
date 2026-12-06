import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.database import MessageStore


class QuoteGemini:
    def __init__(self) -> None:
        self.histories: list[list[dict[str, str]]] = []

    async def generate(
        self,
        history: list[dict[str, str]],
        max_chars: int,
        **options: object,
    ) -> str:
        self.histories.append(history)
        return "Reply."


class QuoteBridge:
    def __init__(self) -> None:
        self.sent: list[str] = []

    async def send(
        self,
        chat_id: str,
        text: str,
        reply_to_message_id: str | None = None,
    ) -> None:
        self.sent.append(text)


class QuotedMessageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.store = MessageStore(
            str(Path(self.directory.name) / "quoted-messages.db")
        )

    def tearDown(self) -> None:
        self.directory.cleanup()

    def save_quoted_message(
        self,
        message_id: str,
        *,
        quoted_text: str | None = "Quoted text",
        media_type: str = "text",
        quoted_sender_jid: str | None = None,
        quoted_username: str | None = None,
        quoted_is_bot: bool = False,
        quoted_is_owner: bool = False,
        is_group: bool = False,
    ) -> str:
        chat_id = "group@g.us" if is_group else f"private-{message_id}"
        self.store.save_incoming(
            {
                "message_id": message_id,
                "chat_id": chat_id,
                "sender_id": "current-user@s.whatsapp.net",
                "sender_name": "Current Member",
                "text": "Question about this",
                "is_group": is_group,
                "quoted": {
                    "stanza_id": "original-message",
                    "sender_jid": quoted_sender_jid,
                    "username": quoted_username,
                    "text": quoted_text,
                    "media_type": media_type,
                },
                "quoted_is_bot": quoted_is_bot,
                "quoted_is_owner": quoted_is_owner,
            }
        )
        self.store.mark_processed(message_id)
        return chat_id

    def test_text_quote_resolves_contact_and_escapes_prompt_text(self) -> None:
        self.store.save_contact(
            "alice1@s.whatsapp.net",
            None,
            "Alice",
        )
        chat_id = self.save_quoted_message(
            "text-quote",
            quoted_text='A "quoted" line\nnext',
            quoted_sender_jid="alice1@s.whatsapp.net",
        )

        self.assertEqual(
            self.store.history(chat_id, False, None),
            [
                {
                    "role": "user",
                    "content": (
                        '[Replying to Alice: "A \\"quoted\\" linenext"]\n'
                        "Question about this"
                    ),
                }
            ],
        )

    def test_caption_quote_uses_quoted_caption_text(self) -> None:
        chat_id = self.save_quoted_message(
            "caption-quote",
            quoted_text="Photo caption",
            media_type="image",
        )

        self.assertEqual(
            self.store.history(chat_id, False, None)[0]["content"],
            '[Replying to unknown: "Photo caption"]\nQuestion about this',
        )

    def test_media_quote_without_text_keeps_its_media_type(self) -> None:
        chat_id = self.save_quoted_message(
            "media-quote",
            quoted_text=None,
            media_type="audio",
        )

        self.assertEqual(
            self.store.history(chat_id, False, None)[0]["content"],
            "[Replying to unknown: a audio message with no text]\n"
            "Question about this",
        )

    def test_bot_and_owner_quote_senders_use_reserved_labels(self) -> None:
        bot_chat_id = self.save_quoted_message(
            "bot-quote",
            quoted_is_bot=True,
        )
        owner_chat_id = self.save_quoted_message(
            "owner-quote",
            quoted_is_owner=True,
        )

        self.assertTrue(
            self.store.history(bot_chat_id, False, None)[0]["content"].startswith(
                '[Replying to Gumbliyas: "Quoted text"]'
            )
        )
        self.assertTrue(
            self.store.history(owner_chat_id, False, None)[0]["content"].startswith(
                '[Replying to OWNER: "Quoted text"]'
            )
        )

    def test_contact_can_be_resolved_by_username(self) -> None:
        self.store.save_contact(None, None, "Alice", "Alice.User")
        chat_id = self.save_quoted_message(
            "username-quote",
            quoted_username="alice.user",
        )

        self.assertIn(
            "Replying to Alice",
            self.store.history(chat_id, False, None)[0]["content"],
        )

    def test_quoted_text_is_truncated_and_controls_are_removed(self) -> None:
        chat_id = self.save_quoted_message(
            "long-quote",
            quoted_text="a" * 1001 + "\x00",
        )
        content = self.store.history(chat_id, False, None)[0]["content"]
        quoted_text = content.split('"', 2)[1]

        self.assertEqual(len(quoted_text), 1000)
        self.assertNotIn("\x00", content)

    def test_group_quote_preserves_current_sender_and_contact_labels(self) -> None:
        self.store.save_contact("alice1@s.whatsapp.net", None, "Alice")
        chat_id = self.save_quoted_message(
            "group-quote",
            quoted_sender_jid="alice1@s.whatsapp.net",
            is_group=True,
        )

        self.assertEqual(
            self.store.history(chat_id, True, None)[0]["content"],
            'Current Member: [Replying to Alice: "Quoted text"]\n'
            "Question about this",
        )

    def test_webhook_passes_quoted_context_to_gemini_history(self) -> None:
        settings = Settings(
            gemini_api_key="test-key",
            webhook_token="webhook-secret",
            bridge_token="bridge-secret",
            database_path=str(Path(self.directory.name) / "api.db"),
            enable_typing_indicator=False,
            quote_replies="off",
        )
        bridge = QuoteBridge()
        gemini = QuoteGemini()
        with (
            patch("app.main.WhatsAppBridge", return_value=bridge),
            patch("app.main.GeminiClient", return_value=gemini),
        ):
            from app.main import create_app

            with TestClient(create_app(settings)) as client:
                client.app.state.store.save_contact(
                    "alice1@s.whatsapp.net",
                    None,
                    "Alice",
                )
                response = client.post(
                    "/webhooks/whatsapp",
                    headers={"X-Webhook-Token": "webhook-secret"},
                    json={
                        "message_id": "api-quoted-message",
                        "chat_id": "private-chat",
                        "sender_id": "user@s.whatsapp.net",
                        "text": "What does this mean?",
                        "is_group": False,
                        "quoted": {
                            "stanza_id": "original-message",
                            "sender_jid": "alice1@s.whatsapp.net",
                            "text": "Hello there",
                            "media_type": "text",
                        },
                    },
                )

        self.assertEqual(response.json(), {"status": "accepted"})
        self.assertEqual(
            gemini.histories[0][-1]["content"],
            '[Replying to Alice: "Hello there"]\nWhat does this mean?',
        )
        self.assertEqual(bridge.sent, ["Reply"])

    def test_api_resolves_bot_and_owner_quote_senders_and_group_addressing(self) -> None:
        settings = Settings(
            gemini_api_key="test-key",
            webhook_token="webhook-secret",
            bridge_token="bridge-secret",
            owner_numbers="owner1",
            database_path=str(Path(self.directory.name) / "sender-resolution.db"),
            enable_typing_indicator=False,
            quote_replies="off",
        )
        bridge = QuoteBridge()
        gemini = QuoteGemini()
        with (
            patch("app.main.WhatsAppBridge", return_value=bridge),
            patch("app.main.GeminiClient", return_value=gemini),
        ):
            from app.main import create_app

            with TestClient(create_app(settings)) as client:
                headers = {"X-Webhook-Token": "webhook-secret"}
                bot_response = client.post(
                    "/webhooks/whatsapp",
                    headers=headers,
                    json={
                        "message_id": "bot-quoted-api",
                        "chat_id": "group@g.us",
                        "sender_id": "user@s.whatsapp.net",
                        "sender_name": "Member",
                        "text": "What does this mean?",
                        "is_group": True,
                        "bot_jids": ["bot@s.whatsapp.net"],
                        "quoted": {
                            "stanza_id": "bot-message",
                            "sender_jid": "bot@s.whatsapp.net",
                            "text": "Bot response",
                            "media_type": "text",
                        },
                    },
                )
                owner_response = client.post(
                    "/webhooks/whatsapp",
                    headers=headers,
                    json={
                        "message_id": "owner-quoted-api",
                        "chat_id": "private-chat",
                        "sender_id": "user2@s.whatsapp.net",
                        "text": "What does this mean?",
                        "is_group": False,
                        "quoted": {
                            "stanza_id": "owner-message",
                            "sender_jid": "owner1@s.whatsapp.net",
                            "text": "Owner response",
                            "media_type": "text",
                        },
                    },
                )

        self.assertEqual(bot_response.json(), {"status": "accepted"})
        self.assertEqual(owner_response.json(), {"status": "accepted"})
        self.assertIn(
            '[Replying to Gumbliyas: "Bot response"]',
            gemini.histories[0][-1]["content"],
        )
        self.assertIn(
            '[Replying to OWNER: "Owner response"]',
            gemini.histories[1][-1]["content"],
        )
        self.assertEqual(len(bridge.sent), 2)


if __name__ == "__main__":
    unittest.main()
