import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

from app.commands import HELP_TEXT, NOT_OWNER_TEXT, UNKNOWN_COMMAND_TEXT
from app.config import Settings
from app.database import MessageStore


class StubGemini:
    def __init__(self) -> None:
        self.histories: list[list[dict[str, str]]] = []
        self.generate_options: list[dict[str, object]] = []
        self.classifier_calls: list[tuple[list[dict[str, str]], str]] = []
        self.classifier_result = True
        self.classifier_results: list[bool] = []
        self.classifier_error: Exception | None = None
        self.reply_text = "تمام يا صاحبي!"

    async def generate(
        self,
        history: list[dict[str, str]],
        max_chars: int,
        **options: object,
    ) -> str:
        self.histories.append(history)
        self.generate_options.append(options)
        return self.reply_text

    async def is_group_message_addressed(
        self,
        history: list[dict[str, str]],
        new_message: str,
        *,
        chat_ref: str = "",
    ) -> bool:
        self.classifier_calls.append((history, new_message))
        if self.classifier_error is not None:
            raise self.classifier_error
        if self.classifier_results:
            return self.classifier_results.pop(0)
        return self.classifier_result


class StubBridge:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []
        self.reply_to_message_ids: list[str | None] = []
        self.presence_events: list[tuple[str, str]] = []

    async def send(
        self,
        chat_id: str,
        text: str,
        reply_to_message_id: str | None = None,
    ) -> None:
        self.sent.append((chat_id, text))
        self.reply_to_message_ids.append(reply_to_message_id)

    async def start_presence(self, chat_id: str) -> None:
        self.presence_events.append(("start", chat_id))

    async def stop_presence(self, chat_id: str) -> None:
        self.presence_events.append(("stop", chat_id))


class FailingBridge(StubBridge):
    async def send(
        self,
        chat_id: str,
        text: str,
        reply_to_message_id: str | None = None,
    ) -> None:
        self.sent.append((chat_id, text))
        self.reply_to_message_ids.append(reply_to_message_id)
        raise httpx.ReadTimeout("delivery timeout")


class FlakyGemini(StubGemini):
    async def generate(
        self,
        history: list[dict[str, str]],
        max_chars: int,
        **options: object,
    ) -> str:
        self.histories.append(history)
        self.generate_options.append(options)
        if len(self.histories) == 1:
            raise httpx.ReadTimeout("temporary timeout")
        return "تمام يا صاحبي!"


class WebhookTests(unittest.TestCase):
    def setUp(self) -> None:
        random_patcher = patch("app.main.random.random", return_value=0.99)
        random_patcher.start()
        self.addCleanup(random_patcher.stop)

    def test_ignored_message_does_not_start_typing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                enable_typing_indicator=True,
            )
            bridge = StubBridge()
            with patch("app.main.WhatsAppBridge", return_value=bridge):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "ignored-private",
                            "chat_id": "private-chat",
                            "sender_id": "sender",
                            "text": "No trigger here",
                            "is_group": False,
                        },
                    )

            self.assertEqual(response.json(), {"status": "ignored"})
            self.assertEqual(bridge.presence_events, [])

    def test_group_quotes_trigger_and_private_default_does_not(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                enable_typing_indicator=False,
                quote_replies="groups",
            )
            bridge = StubBridge()
            gemini = StubGemini()
            with (
                patch("app.main.WhatsAppBridge", return_value=bridge),
                patch("app.main.GeminiClient", return_value=gemini),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    headers = {"X-Webhook-Token": "webhook-secret"}
                    group_response = client.post(
                        "/webhooks/whatsapp",
                        headers=headers,
                        json={
                            "message_id": "group-quote-source",
                            "chat_id": "group@g.us",
                            "sender_id": "member",
                            "text": "جمبلياص؟",
                            "is_group": True,
                            "is_mentioned": True,
                        },
                    )
                    private_response = client.post(
                        "/webhooks/whatsapp",
                        headers=headers,
                        json={
                            "message_id": "private-no-quote",
                            "chat_id": "private-chat",
                            "sender_id": "sender",
                            "text": "سؤال؟",
                            "is_group": False,
                        },
                    )

            self.assertEqual(group_response.json(), {"status": "accepted"})
            self.assertEqual(private_response.json(), {"status": "accepted"})
            self.assertEqual(
                bridge.reply_to_message_ids,
                ["group-quote-source", None],
            )

    def test_private_quote_is_used_when_another_message_arrives_during_generation(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = str(Path(directory) / "messages.db")
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=database_path,
                enable_typing_indicator=False,
                quote_replies="all",
            )

            class GeminiWithConcurrentMessage(StubGemini):
                async def generate(
                    self,
                    history: list[dict[str, str]],
                    max_chars: int,
                    **options: object,
                ) -> str:
                    self.histories.append(history)
                    self.generate_options.append(options)
                    MessageStore(database_path).save_incoming(
                        {
                            "message_id": "arrived-during-generation",
                            "chat_id": "private-chat",
                            "sender_id": "sender",
                            "text": "Follow-up",
                            "is_group": False,
                        }
                    )
                    return "تمام يا صاحبي!"

            gemini = GeminiWithConcurrentMessage()
            bridge = StubBridge()
            with (
                patch("app.main.WhatsAppBridge", return_value=bridge),
                patch("app.main.GeminiClient", return_value=gemini),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "private-trigger",
                            "chat_id": "private-chat",
                            "sender_id": "sender",
                            "text": "سؤال؟",
                            "is_group": False,
                        },
                    )

            self.assertEqual(response.json(), {"status": "accepted"})
            self.assertEqual(bridge.reply_to_message_ids, ["private-trigger"])

    def test_disabled_group_rate_limit_skips_database_count(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                group_max_replies=0,
            )
            gemini = StubGemini()
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
                patch.object(
                    MessageStore,
                    "count_group_replies_since",
                    autospec=True,
                    side_effect=AssertionError("Disabled rate limit must skip counting"),
                ),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "unlimited-group-message",
                            "chat_id": "group@g.us",
                            "sender_id": "member",
                            "text": "جمبلياص ساعدني؟",
                            "is_group": True,
                        },
                    )

            self.assertEqual(response.json(), {"status": "accepted"})
            self.assertEqual(len(gemini.histories), 1)

    def test_group_rate_limit_prevents_another_reply(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = str(Path(directory) / "messages.db")
            store = MessageStore(database_path)
            for index in range(10):
                store.add_assistant_message("group@g.us", True, f"reply {index}")

            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=database_path,
                group_max_replies=10,
                group_window_minutes=10,
            )
            gemini = StubGemini()
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers=headers,
                        json={
                            "message_id": "rate-limited",
                            "chat_id": "group@g.us",
                            "sender_id": "person@s.whatsapp.net",
                            "text": "جمبلياص ممكن تساعدنا؟",
                            "is_group": True,
                        },
                    )

            self.assertEqual(response.json(), {"status": "ignored"})
            self.assertEqual(gemini.histories, [])
            self.assertEqual(bridge.sent, [])

    def test_group_followup_from_active_sender_needs_no_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = StubGemini()
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "group@g.us",
                                "sender_id": "member-a",
                                "text": text,
                                "is_group": True,
                            },
                        )
                        for message_id, text in (
                            ("group-trigger", "جمبلياص صباح الخير"),
                            ("group-follow-up", "طب اعمل ايه؟"),
                        )
                    ]

            self.assertEqual(
                [response.json()["status"] for response in responses],
                ["accepted", "accepted"],
            )
            self.assertEqual(len(gemini.histories), 2)
            self.assertEqual(gemini.classifier_calls, [])

    def test_interleaving_member_keeps_group_active_without_classifier(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = StubGemini()
            gemini.classifier_results = [False, True]
            bridge = StubBridge()

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers={"X-Webhook-Token": "webhook-secret"},
                            json={
                                "message_id": message_id,
                                "chat_id": "group@g.us",
                                "sender_id": sender_id,
                                "text": text,
                                "is_group": True,
                            },
                        )
                        for message_id, sender_id, text in (
                            ("trigger", "member-a", "جمبلياص صباح الخير"),
                            ("interleaved", "member-b", "ايه ده؟"),
                            ("follow-up", "member-a", "طب اعمل ايه؟"),
                        )
                    ]

            self.assertEqual(
                [response.json()["status"] for response in responses],
                ["accepted", "accepted", "accepted"],
            )
            self.assertEqual(gemini.classifier_calls, [])
            self.assertEqual(len(gemini.histories), 3)

    def test_group_followup_uses_reply_model_without_classifier(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = StubGemini()
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "group@g.us",
                                "sender_id": sender_id,
                                "text": text,
                                "is_group": True,
                            },
                        )
                        for message_id, sender_id, text in (
                            ("trigger", "member-a", "جمبلياص صباح الخير"),
                            ("ambiguous", "member-b", "ممكن توضح أكتر؟"),
                        )
                    ]

            self.assertEqual(
                [response.json()["status"] for response in responses],
                ["accepted", "accepted"],
            )
            self.assertEqual(gemini.classifier_calls, [])
            self.assertEqual(len(gemini.histories), 2)
            self.assertEqual(len(bridge.sent), 2)

    def test_ambiguous_group_message_is_ignored_when_classifier_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                group_ai_intent_check=False,
            )
            gemini = StubGemini()
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "group@g.us",
                                "sender_id": sender_id,
                                "text": text,
                                "is_group": True,
                            },
                        )
                        for message_id, sender_id, text in (
                            ("trigger", "member-a", "جمبلياص صباح الخير"),
                            ("ambiguous", "member-b", "ممكن توضح أكتر؟"),
                        )
                    ]

            self.assertEqual(
                [response.json()["status"] for response in responses],
                ["accepted", "accepted"],
            )
            self.assertEqual(gemini.classifier_calls, [])
            self.assertEqual(len(gemini.histories), 2)

    def test_group_explicit_bot_signals_are_considered_when_other_member_is_mentioned(self) -> None:
        for extra_fields in (
            {
                "is_mentioned": True,
                "mentioned_jids": ["bot@s.whatsapp.net", "other@s.whatsapp.net"],
                "bot_jids": ["bot@s.whatsapp.net"],
            },
            {
                "quoted_message_id": "quoted-message",
                "quoted_participant": "other@s.whatsapp.net",
                "bot_jids": ["bot@s.whatsapp.net"],
            },
        ):
            with self.subTest(extra_fields=extra_fields):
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
                            response = client.post(
                                "/webhooks/whatsapp",
                                headers={"X-Webhook-Token": "webhook-secret"},
                                json={
                                    "message_id": "not-for-bot",
                                    "chat_id": "group@g.us",
                                    "sender_id": "member-a",
                                    "text": "جمبلياص ساعده",
                                    "is_group": True,
                                    **extra_fields,
                                },
                            )

                    self.assertEqual(response.json(), {"status": "accepted"})
                    self.assertEqual(len(gemini.histories), 1)

    def test_group_messages_from_bot_sender_are_ignored(self) -> None:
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
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "from-bot",
                            "chat_id": "group@g.us",
                            "sender_id": "bot@s.whatsapp.net",
                            "bot_jids": ["bot@s.whatsapp.net"],
                            "text": "جمبلياص hello",
                            "is_group": True,
                        },
                    )

            self.assertEqual(response.json(), {"status": "ignored"})
            self.assertEqual(gemini.histories, [])

    def test_group_followup_from_other_sender_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = StubGemini()
            gemini.classifier_result = False
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "group@g.us",
                                "sender_id": sender_id,
                                "text": text,
                                "is_group": True,
                            },
                        )
                        for message_id, sender_id, text in (
                            ("trigger-a", "member-a", "جمبلياص صباح الخير"),
                            ("follow-up-b", "member-b", "طب اعمل ايه؟"),
                            ("follow-up-a", "member-a", "كمل"),
                        )
                    ]

            self.assertEqual(
                [response.json()["status"] for response in responses],
                ["accepted", "accepted", "accepted"],
            )
            self.assertEqual(gemini.classifier_calls, [])
            self.assertEqual(len(gemini.histories), 3)

    def test_group_explicit_trigger_switches_active_sender(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = StubGemini()
            gemini.classifier_results = [False, True]
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "group@g.us",
                                "sender_id": sender_id,
                                "text": text,
                                "is_group": True,
                            },
                        )
                        for message_id, sender_id, text in (
                            ("trigger-a", "member-a", "جمبلياص صباح الخير"),
                            ("trigger-b", "member-b", "ممكن تساعد يا جمبلياص؟"),
                            ("follow-up-a", "member-a", "كمل"),
                            ("follow-up-b", "member-b", "طب كمل"),
                        )
                    ]

            self.assertEqual(
                [response.json()["status"] for response in responses],
                ["accepted", "accepted", "accepted", "accepted"],
            )
            self.assertEqual(gemini.classifier_calls, [])
            self.assertEqual(len(gemini.histories), 4)

    def test_group_stop_phrase_closes_active_sender_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = StubGemini()
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "group@g.us",
                                "sender_id": "member-a",
                                "sender_name": "Member A",
                                "text": text,
                                "is_group": True,
                            },
                        )
                        for message_id, text in (
                            ("trigger", "جمبلياص صباح الخير"),
                            ("stop", "خلاص"),
                            ("after-stop", "كمل"),
                            ("explicit-trigger", "جمبلياص كمل"),
                            ("after-trigger", "كمل"),
                        )
                    ]

            self.assertEqual(
                [response.json()["status"] for response in responses],
                ["accepted", "ignored", "ignored", "accepted", "accepted"],
            )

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

            self.assertEqual(first.json(), {"status": "accepted"})
            self.assertEqual(duplicate.json(), {"status": "duplicate"})
            self.assertEqual(
                gemini.histories[0],
                [{"role": "user", "content": "عامل ايه؟"}],
            )
            self.assertEqual(bridge.sent, [("123@s.whatsapp.net", "تمام يا صاحبي!")])

    def test_private_follow_up_replies_inside_active_window(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                active_conversation_minutes=10,
            )
            gemini = StubGemini()
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    triggered = client.post(
                        "/webhooks/whatsapp",
                        headers=headers,
                        json={
                            "message_id": "trigger",
                            "chat_id": "123@s.whatsapp.net",
                            "sender_id": "123@s.whatsapp.net",
                            "text": "מה الأخبار؟",
                            "is_group": False,
                        },
                    )
                    follow_up = client.post(
                        "/webhooks/whatsapp",
                        headers=headers,
                        json={
                            "message_id": "follow-up",
                            "chat_id": "123@s.whatsapp.net",
                            "sender_id": "123@s.whatsapp.net",
                            "text": "الجو حلو النهاردة",
                            "is_group": False,
                        },
                    )

            self.assertEqual(triggered.json(), {"status": "accepted"})
            self.assertEqual(follow_up.json(), {"status": "accepted"})
            self.assertEqual(len(gemini.histories), 2)
            self.assertEqual(len(bridge.sent), 2)

    def test_stop_phrase_closes_window_until_explicit_trigger(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = StubGemini()
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}
            chat_id = "123@s.whatsapp.net"

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    messages = (
                        ("trigger", "عامل ايه؟"),
                        ("stop", "كفاية"),
                        ("after-stop", "الجو حلو"),
                        ("new-trigger", "ممكن تساعدني؟"),
                        ("after-trigger", "الجو حلو تاني"),
                    )
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": chat_id,
                                "sender_id": chat_id,
                                "text": text,
                                "is_group": False,
                            },
                        )
                        for message_id, text in messages
                    ]

            self.assertEqual(
                [response.json()["status"] for response in responses],
                ["accepted", "ignored", "ignored", "accepted", "accepted"],
            )
            self.assertEqual(len(gemini.histories), 3)
            self.assertEqual(len(bridge.sent), 3)

    def test_failed_generation_can_be_retried_without_duplicate_replies(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = FlakyGemini()
            bridge = StubBridge()
            payload = {
                "message_id": "retryable-message",
                "chat_id": "123@s.whatsapp.net",
                "sender_id": "123@s.whatsapp.net",
                "text": "عامل ايه؟",
                "is_group": False,
            }
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    with self.assertLogs("app.main", level="ERROR"):
                        first = client.post(
                            "/webhooks/whatsapp", json=payload, headers=headers
                        )
                    retry = client.post(
                        "/webhooks/whatsapp", json=payload, headers=headers
                    )
                    duplicate = client.post(
                        "/webhooks/whatsapp", json=payload, headers=headers
                    )

            self.assertEqual(first.json(), {"status": "accepted"})
            self.assertEqual(retry.json(), {"status": "accepted"})
            self.assertEqual(duplicate.json(), {"status": "duplicate"})
            self.assertEqual(len(gemini.histories), 2)
            self.assertEqual(bridge.sent, [("123@s.whatsapp.net", "تمام يا صاحبي!")])
            self.assertEqual(
                bridge.presence_events,
                [
                    ("start", "123@s.whatsapp.net"),
                    ("stop", "123@s.whatsapp.net"),
                    ("start", "123@s.whatsapp.net"),
                    ("stop", "123@s.whatsapp.net"),
                ],
            )

    def test_delivery_failure_is_not_repeated_for_duplicate_message(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = StubGemini()
            bridge = FailingBridge()
            payload = {
                "message_id": "delivery-failure",
                "chat_id": "123@s.whatsapp.net",
                "sender_id": "123@s.whatsapp.net",
                "text": "عامل ايه؟",
                "is_group": False,
            }
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    with self.assertLogs("app.main", level="ERROR"):
                        first = client.post(
                            "/webhooks/whatsapp", json=payload, headers=headers
                        )
                    duplicate = client.post(
                        "/webhooks/whatsapp", json=payload, headers=headers
                    )

            self.assertEqual(first.json(), {"status": "accepted"})
            self.assertEqual(duplicate.json(), {"status": "duplicate"})
            self.assertEqual(len(gemini.histories), 1)
            self.assertEqual(len(bridge.sent), 1)
            self.assertEqual(
                bridge.presence_events,
                [("start", "123@s.whatsapp.net"), ("stop", "123@s.whatsapp.net")],
            )

    def test_owner_commands_and_public_help_never_enter_conversation_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                owner_numbers="+1 (555) 123-4567",
            )
            gemini = StubGemini()
            bridge = StubBridge()

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    non_owner_help = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "public-help",
                            "chat_id": "private-chat",
                            "sender_id": "other@s.whatsapp.net",
                            "text": "/help",
                            "is_group": False,
                        },
                    )
                    non_owner_command = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "forbidden-pause",
                            "chat_id": "private-chat",
                            "sender_id": "other@s.whatsapp.net",
                            "text": "/pause",
                            "is_group": False,
                        },
                    )
                    owner_help = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "owner-help",
                            "chat_id": "private-chat",
                            "sender_id": "123456789@lid",
                            "sender_ids": [
                                "123456789@lid",
                                "15551234567:2@s.whatsapp.net",
                            ],
                            "text": "/help",
                            "is_group": False,
                        },
                    )
                    history = client.app.state.store.history(
                        "private-chat", False, 20
                    )

            self.assertEqual(non_owner_help.json(), {"status": "command"})
            self.assertEqual(non_owner_command.json(), {"status": "command"})
            self.assertEqual(owner_help.json(), {"status": "command"})
            self.assertEqual(len(bridge.sent), 3)
            self.assertEqual(bridge.sent[0][1], HELP_TEXT)
            self.assertEqual(bridge.sent[1][1], NOT_OWNER_TEXT)
            self.assertEqual(bridge.sent[2][1], HELP_TEXT)
            self.assertEqual(history, [])
            self.assertEqual(gemini.histories, [])

    def test_non_owner_command_access_and_unknown_command_behavior(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                owner_numbers="15551234567",
            )
            gemini = StubGemini()
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    def post(
                        message_id: str,
                        text: str,
                        sender_id: str,
                    ) -> httpx.Response:
                        return client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "command-test-group@g.us",
                                "sender_id": sender_id,
                                "text": text,
                                "is_group": True,
                            },
                        )

                    ignored_unknown = post(
                        "unknown-public",
                        "/not-a-command",
                        "other@lid",
                    )
                    forbidden_usage = post(
                        "forbidden-usage",
                        "/usage all",
                        "other@lid",
                    )
                    throttled_model = post(
                        "throttled-model",
                        "/model",
                        "other@lid",
                    )
                    public_help = post(
                        "public-help",
                        "/help",
                        "other@lid",
                    )
                    owner_unknown = post(
                        "unknown-owner",
                        "/not-a-command",
                        "15551234567@s.whatsapp.net",
                    )
                    history = client.app.state.store.history(
                        "command-test-group@g.us",
                        True,
                        20,
                    )

            self.assertEqual(ignored_unknown.json(), {"status": "ignored"})
            self.assertEqual(forbidden_usage.json(), {"status": "command"})
            self.assertEqual(throttled_model.json(), {"status": "ignored"})
            self.assertEqual(public_help.json(), {"status": "command"})
            self.assertEqual(owner_unknown.json(), {"status": "command"})
            self.assertEqual(
                bridge.sent,
                [
                    ("command-test-group@g.us", NOT_OWNER_TEXT),
                    ("command-test-group@g.us", HELP_TEXT),
                    ("command-test-group@g.us", UNKNOWN_COMMAND_TEXT),
                ],
            )
            self.assertEqual(history, [])
            self.assertEqual(gemini.histories, [])

    def test_every_owner_command_returns_english_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                owner_numbers="15551234567",
                allow_whoami=True,
            )
            gemini = StubGemini()
            bridge = StubBridge()
            async_client_type = httpx.AsyncClient

            def async_client_factory(
                *args: object,
                **kwargs: object,
            ) -> httpx.AsyncClient:
                return async_client_type(
                    *args,
                    transport=httpx.MockTransport(
                        lambda _: httpx.Response(
                            200,
                            json={
                                "models": [
                                    {
                                        "name": "models/gemini-test-flash",
                                        "supportedGenerationMethods": [
                                            "generateContent"
                                        ],
                                    }
                                ]
                            },
                        )
                    ),
                    **kwargs,
                )

            commands = [
                "/help",
                "/model",
                "/model missing-model",
                "/model gemini-test-flash",
                "/models",
                "/usage all",
                "/usage invalid",
                "/status",
                "/intent on",
                "/intent invalid",
                "/pause",
                "/resume",
                "/whoami",
                "/not-a-command",
            ]
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
                patch(
                    "app.main.httpx.AsyncClient",
                    side_effect=async_client_factory,
                ),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers={"X-Webhook-Token": "webhook-secret"},
                            json={
                                "message_id": f"english-command-{index}",
                                "chat_id": "15551234567@s.whatsapp.net",
                                "sender_id": "15551234567@s.whatsapp.net",
                                "text": command_text,
                                "is_group": False,
                            },
                        )
                        for index, command_text in enumerate(commands)
                    ]

            self.assertTrue(all(response.json()["status"] == "command" for response in responses))
            self.assertEqual(len(bridge.sent), len(commands))
            for _, response_text in bridge.sent:
                self.assertFalse(
                    any("\u0600" <= character <= "\u06ff" for character in response_text),
                    response_text,
                )
            self.assertEqual(bridge.sent[0][1], HELP_TEXT)
            self.assertIn("Current model:", bridge.sent[1][1])
            self.assertEqual(
                bridge.sent[2][1],
                "Model not found. Use /models to list the available ones.",
            )
            self.assertEqual(
                bridge.sent[3][1],
                "Model changed to gemini-test-flash.",
            )
            self.assertEqual(bridge.sent[4][1], "gemini-test-flash")
            self.assertIn("Gemini usage", bridge.sent[5][1])
            self.assertIn("Usage: /usage", bridge.sent[6][1])
            self.assertIn("Paused:", bridge.sent[7][1])
            self.assertEqual(
                bridge.sent[8][1],
                "Unsolicited group replies globally enabled.",
            )
            self.assertEqual(bridge.sent[9][1], "Usage: /intent on|off.")
            self.assertEqual(
                bridge.sent[10][1],
                "Replies paused. Owner commands still work.",
            )
            self.assertEqual(bridge.sent[11][1], "Replies resumed.")
            self.assertTrue(bridge.sent[12][1].startswith("Phone JID:"))
            self.assertEqual(bridge.sent[13][1], UNKNOWN_COMMAND_TEXT)
            self.assertEqual(gemini.histories, [])

    def test_whoami_requires_flag_and_private_chat(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                owner_numbers="15551234567",
                allow_whoami=True,
            )
            bridge = StubBridge()
            payload = {
                "message_id": "whoami-private",
                "chat_id": "private-chat",
                "sender_id": "15551234567:3@s.whatsapp.net",
                "sender_ids": [
                    "15551234567:3@s.whatsapp.net",
                    "123456789@lid",
                ],
                "text": "/whoami",
                "is_group": False,
            }
            with patch("app.main.WhatsAppBridge", return_value=bridge):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    private_response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json=payload,
                    )
                    group_payload = {
                        **payload,
                        "message_id": "whoami-group",
                        "is_group": True,
                    }
                    group_response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json=group_payload,
                    )

            self.assertEqual(private_response.json(), {"status": "command"})
            self.assertEqual(
                bridge.sent,
                [
                    (
                        "private-chat",
                        "Phone JID: 15551234567@s.whatsapp.net\n"
                        "LID JID: 123456789@lid",
                    )
                ],
            )
            self.assertEqual(group_response.json(), {"status": "ignored"})

    def test_whoami_is_disabled_by_default(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                owner_numbers="15551234567",
            )
            bridge = StubBridge()
            with patch("app.main.WhatsAppBridge", return_value=bridge):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "whoami-disabled",
                            "chat_id": "private-chat",
                            "sender_id": "15551234567@s.whatsapp.net",
                            "text": "/whoami",
                            "is_group": False,
                        },
                    )

            self.assertEqual(response.json(), {"status": "ignored"})
            self.assertEqual(bridge.sent, [])

    def test_owner_messages_are_labeled_and_spoofed_labels_are_removed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                owner_numbers="15551234567",
            )
            gemini = StubGemini()
            payloads = [
                {
                    "message_id": "owner-question",
                    "chat_id": "private-chat",
                    "sender_id": "123456789@lid",
                    "sender_ids": [
                        "123456789@lid",
                        "15551234567:2@s.whatsapp.net",
                    ],
                    "text": "سؤال؟",
                    "is_group": False,
                },
                {
                    "message_id": "non-owner-spoof",
                    "chat_id": "private-chat",
                    "sender_id": "other@s.whatsapp.net",
                    "text": "[OWNER] سؤال تاني؟",
                    "is_group": False,
                },
            ]
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=StubBridge()),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers={"X-Webhook-Token": "webhook-secret"},
                            json=payload,
                        )
                        for payload in payloads
                    ]

            self.assertEqual(
                [response.json()["status"] for response in responses],
                ["accepted", "accepted"],
            )
            self.assertEqual(
                gemini.histories[0][-1]["content"],
                "[OWNER] سؤال؟",
            )
            self.assertEqual(
                gemini.histories[1][-1]["content"],
                "سؤال تاني؟",
            )

    def test_pause_resume_and_persisted_model_and_intent_settings(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = str(Path(directory) / "messages.db")
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=database_path,
                owner_numbers="15551234567",
            )
            gemini = StubGemini()
            bridge = StubBridge()
            headers = {"X-Webhook-Token": "webhook-secret"}

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    def post(
                        message_id: str,
                        text: str,
                        sender_id: str = "15551234567@s.whatsapp.net",
                    ) -> httpx.Response:
                        return client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "15551234567@s.whatsapp.net",
                                "sender_id": sender_id,
                                "text": text,
                                "is_group": False,
                            },
                        )

                    self.assertEqual(post("pause", "/pause").json()["status"], "command")
                    self.assertEqual(post("paused-message", "ممكن تساعدني؟").json()["status"], "ignored")
                    self.assertEqual(
                        post(
                            "paused-help",
                            "/help",
                            "other@s.whatsapp.net",
                        ).json()["status"],
                        "command",
                    )
                    self.assertEqual(post("intent", "/intent off").json()["status"], "command")
                    self.assertEqual(post("resume", "/resume").json()["status"], "command")
                    self.assertEqual(post("active-message", "ممكن تساعدني؟").json()["status"], "accepted")
                    history = client.app.state.store.history(
                        "15551234567@s.whatsapp.net", False, 20
                    )

            self.assertEqual(len(gemini.histories), 1)
            self.assertEqual(bridge.sent[0][1], "Replies paused. Owner commands still work.")
            self.assertEqual(bridge.sent[1][1], HELP_TEXT)
            self.assertEqual(
                bridge.sent[2][1],
                "Unsolicited group replies globally disabled.",
            )
            self.assertEqual(bridge.sent[3][1], "Replies resumed.")
            self.assertNotIn("/pause", str(history))
            self.assertNotIn("/resume", str(history))

            reopened_settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=database_path,
                gemini_model="gemini-from-env",
                group_ai_intent_check=True,
                group_max_replies=0,
                owner_numbers="15551234567",
            )
            reopened_gemini = StubGemini()
            reopened_bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=reopened_gemini),
                patch("app.main.WhatsAppBridge", return_value=reopened_bridge),
            ):
                with TestClient(create_app(reopened_settings)) as client:
                    model_status = client.post(
                        "/webhooks/whatsapp",
                        headers=headers,
                        json={
                            "message_id": "model-status",
                            "chat_id": "15551234567@s.whatsapp.net",
                            "sender_id": "15551234567@s.whatsapp.net",
                            "text": "/model",
                            "is_group": False,
                        },
                    )
                    runtime_status = client.post(
                        "/webhooks/whatsapp",
                        headers=headers,
                        json={
                            "message_id": "runtime-status",
                            "chat_id": "15551234567@s.whatsapp.net",
                            "sender_id": "15551234567@s.whatsapp.net",
                            "text": "/status",
                            "is_group": False,
                        },
                    )

            self.assertIn("gemini-from-env", reopened_bridge.sent[0][1])
            self.assertIn("Unsolicited replies globally: off", reopened_bridge.sent[1][1])
            self.assertIn("Group rate limit: off", reopened_bridge.sent[1][1])
            self.assertEqual(model_status.json(), {"status": "command"})
            self.assertEqual(runtime_status.json(), {"status": "command"})

    def test_model_command_validates_paginated_google_models_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = str(Path(directory) / "messages.db")
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=database_path,
                owner_numbers="15551234567",
            )
            gemini = StubGemini()
            bridge = StubBridge()
            page_tokens: list[str] = []

            def respond(request: httpx.Request) -> httpx.Response:
                token = request.url.params.get("pageToken", "")
                page_tokens.append(token)
                if token:
                    return httpx.Response(
                        200,
                        json={
                            "models": [
                                {
                                    "name": "models/gemini-3.6-flash",
                                    "supportedGenerationMethods": ["generateContent"],
                                }
                            ]
                        },
                    )
                return httpx.Response(
                    200,
                    json={
                        "models": [
                            {
                                "name": "models/gemini-3.8-flash",
                                "supportedGenerationMethods": ["generateContent"],
                            },
                            {
                                "name": "models/not-a-generation-model",
                                "supportedGenerationMethods": ["embedContent"],
                            },
                        ],
                        "nextPageToken": "page-2",
                    },
                )

            async_client_type = httpx.AsyncClient

            def async_client_factory(*args: object, **kwargs: object) -> httpx.AsyncClient:
                return async_client_type(
                    *args,
                    transport=httpx.MockTransport(respond),
                    **kwargs,
                )

            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
                patch("app.main.httpx.AsyncClient", side_effect=async_client_factory),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    for message_id, text in (
                        ("invalid-model", "/model not-a-generation-model"),
                        ("valid-model", "/model gemini-3.8-flash"),
                        ("cached-model", "/model gemini-3.6-flash"),
                    ):
                        client.post(
                            "/webhooks/whatsapp",
                            headers={"X-Webhook-Token": "webhook-secret"},
                            json={
                                "message_id": message_id,
                                "chat_id": "15551234567@s.whatsapp.net",
                                "sender_id": "15551234567@s.whatsapp.net",
                                "text": text,
                                "is_group": False,
                            },
                        )

            self.assertEqual(page_tokens, ["", "page-2"])
            self.assertEqual(
                bridge.sent[0][1],
                "Model not found. Use /models to list the available ones.",
            )
            self.assertEqual(bridge.sent[1][1], "Model changed to gemini-3.8-flash.")
            self.assertEqual(bridge.sent[2][1], "Model changed to gemini-3.6-flash.")
            self.assertEqual(
                MessageStore(database_path).get_setting("gemini_model"),
                "gemini-3.6-flash",
            )

    def test_usage_command_shows_aggregates_and_only_chat_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            database_path = str(Path(directory) / "messages.db")
            store = MessageStore(database_path)
            raw_chat = "15551234567@s.whatsapp.net"
            store.record_usage(
                kind="reply",
                model="gemini-3.8-flash",
                prompt_tokens=10,
                completion_tokens=5,
                thinking_tokens=2,
                chat_ref=store.hash_chat_ref(raw_chat),
            )
            store.record_usage(
                kind="sticker",
                model="gemini-3.8-flash",
                prompt_tokens=20,
                completion_tokens=3,
                thinking_tokens=0,
                chat_ref=store.hash_chat_ref(raw_chat),
            )
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=database_path,
                owner_numbers="15551234567",
            )
            bridge = StubBridge()

            with (
                patch("app.main.GeminiClient", return_value=StubGemini()),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "usage-command",
                            "chat_id": raw_chat,
                            "sender_id": raw_chat,
                            "text": "/usage all",
                            "is_group": False,
                        },
                    )

            report = bridge.sent[0][1]
            self.assertEqual(response.json(), {"status": "command"})
            self.assertIn("reply", report)
            self.assertIn("sticker", report)
            self.assertIn("gemini-3.8-flash", report)
            self.assertIn("Chat 1", report)
            self.assertNotIn(raw_chat, report)

    def test_sticker_gate_generates_with_placeholder_history(self) -> None:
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
                    addressed = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "addressed-sticker",
                            "chat_id": "group@g.us",
                            "sender_id": "member-a",
                            "text": "",
                            "is_group": True,
                            "is_mentioned": True,
                            "mentioned_jids": ["bot@s.whatsapp.net"],
                            "bot_jids": ["bot@s.whatsapp.net"],
                            "sticker_base64": "AQID",
                            "sticker_mime_type": "image/webp",
                            "sticker_is_animated": True,
                        },
                    )
                    ignored = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "unaddressed-sticker",
                            "chat_id": "group@g.us",
                            "sender_id": "member-b",
                            "text": "",
                            "is_group": True,
                            "sticker_base64": "BAUG",
                            "sticker_mime_type": "image/webp",
                        },
                    )
                    history = client.app.state.store.group_conversation_history(
                        "group@g.us",
                        "member-a",
                        6,
                    )

            self.assertEqual(addressed.json(), {"status": "accepted"})
            self.assertEqual(ignored.json(), {"status": "ignored"})
            self.assertEqual(len(gemini.histories), 1)
            self.assertEqual(
                gemini.histories[0][0]["content"],
                "Member: [sticker]",
            )
            self.assertEqual(gemini.generate_options[0]["sticker_base64"], "AQID")
            self.assertEqual(
                [item["content"] for item in history],
                ["Member: [sticker]", "تمام يا صاحبي!"],
            )
            self.assertNotIn("AQID", str(history))

    def test_memory_commands_are_owner_only_and_never_enter_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                owner_numbers="123@lid",
            )
            gemini = StubGemini()
            bridge = StubBridge()
            commands = [
                ("non-owner-remember", "/remember Unauthorized fact", "other@s.whatsapp.net"),
                ("owner-remember", "/remember Likes tea", "123@lid"),
                ("owner-memory", "/memory", "123@lid"),
                ("owner-forget-fact", "/forget 1", "123@lid"),
                ("owner-remember-again", "/remember Likes coffee", "123@lid"),
                ("owner-forget-all", "/forget", "123@lid"),
                ("owner-memory-empty", "/memory", "123@lid"),
            ]
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    responses = [
                        client.post(
                            "/webhooks/whatsapp",
                            headers={"X-Webhook-Token": "webhook-secret"},
                            json={
                                "message_id": message_id,
                                "chat_id": "memory-command-chat",
                                "sender_id": sender_id,
                                "text": text,
                                "is_group": False,
                            },
                        )
                        for message_id, text, sender_id in commands
                    ]
                    facts = client.app.state.store.get_chat_facts(
                        "memory-command-chat"
                    )
                    history = client.app.state.store.history(
                        "memory-command-chat",
                        False,
                        None,
                    )

            self.assertTrue(
                all(response.json() == {"status": "command"} for response in responses)
            )
            self.assertEqual(bridge.sent[0][1], NOT_OWNER_TEXT)
            self.assertIn("Likes tea", bridge.sent[2][1])
            self.assertEqual(bridge.sent[3][1], "Removed fact 1.")
            self.assertEqual(bridge.sent[5][1], "Memory cleared for this chat.")
            self.assertIn("None.", bridge.sent[6][1])
            self.assertEqual(facts, [])
            self.assertEqual(history, [])
            self.assertEqual(gemini.histories, [])

    def test_reply_is_sent_even_when_background_memory_jobs_fail(self) -> None:
        class FailingMemoryGemini(StubGemini):
            async def summarize_chat(
                self,
                messages: list[dict[str, str]],
                previous_summary: str,
                *,
                is_group: bool,
                chat_ref: str,
            ) -> str:
                raise RuntimeError("memory summary failed")

            async def extract_chat_facts(
                self,
                messages: list[dict[str, str]],
                existing_facts: list[str],
                *,
                is_group: bool,
                chat_ref: str,
            ) -> list[str]:
                raise RuntimeError("memory extraction failed")

        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                history_token_budget=1,
                summary_trigger_messages=1,
                fact_extract_every_n_messages=1,
            )
            gemini = FailingMemoryGemini()
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    for index in range(2):
                        message_id = f"prior-{index}"
                        client.app.state.store.save_incoming(
                            {
                                "message_id": message_id,
                                "chat_id": "private-chat",
                                "sender_id": "sender",
                                "text": f"Prior message {index}",
                                "is_group": False,
                            }
                        )
                        client.app.state.store.mark_processed(message_id)
                        client.app.state.store.add_assistant_message(
                            "private-chat",
                            False,
                            f"Prior reply {index}",
                        )
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "memory-job-failure",
                            "chat_id": "private-chat",
                            "sender_id": "sender",
                            "text": "Question?",
                            "is_group": False,
                        },
                    )

            self.assertEqual(response.json(), {"status": "accepted"})
            self.assertEqual(len(gemini.histories), 1)
            self.assertEqual(len(bridge.sent), 1)

    def test_owner_stop_phrase_mutes_silently_and_non_owner_does_not_mute(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                owner_numbers="123@lid",
            )
            gemini = StubGemini()
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    headers = {"X-Webhook-Token": "webhook-secret"}
                    with self.assertLogs("app.main", level="INFO") as logs:
                        owner_stop = client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": "owner-stop",
                                "chat_id": "private-chat",
                                "sender_id": "123@lid",
                                "sender_name": "Owner",
                                "text": "إسكت ٣٠ دقيقة",
                                "is_group": False,
                            },
                        )
                    non_owner_stop = client.post(
                        "/webhooks/whatsapp",
                        headers=headers,
                        json={
                            "message_id": "non-owner-stop",
                            "chat_id": "other-private-chat",
                            "sender_id": "other@s.whatsapp.net",
                            "text": "be quiet",
                            "is_group": False,
                        },
                    )
                    owner_muted = client.app.state.store.is_chat_muted("private-chat")
                    non_owner_muted = client.app.state.store.is_chat_muted(
                        "other-private-chat"
                    )

            self.assertEqual(owner_stop.json(), {"status": "ignored"})
            self.assertEqual(non_owner_stop.json(), {"status": "ignored"})
            self.assertTrue(owner_muted)
            self.assertFalse(non_owner_muted)
            self.assertEqual(gemini.histories, [])
            self.assertEqual(gemini.classifier_calls, [])
            self.assertEqual(bridge.sent, [])
            self.assertIn("reason=owner_stop_phrase_mute", "\n".join(logs.output))
            self.assertNotIn("إسكت", "\n".join(logs.output))
            self.assertNotIn("123@lid", "\n".join(logs.output))

    def test_muted_chat_ignores_non_owner_but_owner_trigger_and_commands_work(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                owner_numbers="123@lid",
            )
            gemini = StubGemini()
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    headers = {"X-Webhook-Token": "webhook-secret"}

                    def post(
                        message_id: str,
                        sender_id: str,
                        text: str,
                    ) -> httpx.Response:
                        return client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "private-chat",
                                "sender_id": sender_id,
                                "sender_name": "Owner",
                                "text": text,
                                "is_group": False,
                            },
                        )

                    muted = post("mute-command", "123@lid", "/mute")
                    non_owner_trigger = post(
                        "non-owner-trigger",
                        "other@s.whatsapp.net",
                        "جمبلياص؟",
                    )
                    still_muted_after_non_owner = (
                        client.app.state.store.is_chat_muted("private-chat")
                    )
                    owner_chatter = post("owner-chatter", "123@lid", "Good morning")
                    still_muted_after_owner_chatter = (
                        client.app.state.store.is_chat_muted("private-chat")
                    )
                    owner_list = post("muted-command", "123@lid", "/muted")
                    trigger_unmute = post("owner-trigger", "123@lid", "جمبلياص؟")
                    timed_mute = post("timed-mute", "123@lid", "/mute 30")
                    command_unmute = post("command-unmute", "123@lid", "/unmute")
                    final_muted = client.app.state.store.is_chat_muted("private-chat")

            self.assertEqual(muted.json(), {"status": "command"})
            self.assertEqual(non_owner_trigger.json(), {"status": "ignored"})
            self.assertEqual(owner_chatter.json(), {"status": "ignored"})
            self.assertEqual(owner_list.json(), {"status": "command"})
            self.assertEqual(trigger_unmute.json(), {"status": "accepted"})
            self.assertEqual(timed_mute.json(), {"status": "command"})
            self.assertEqual(command_unmute.json(), {"status": "command"})
            self.assertTrue(still_muted_after_non_owner)
            self.assertTrue(still_muted_after_owner_chatter)
            self.assertFalse(final_muted)
            self.assertEqual(len(gemini.histories), 1)
            self.assertEqual(gemini.classifier_calls, [])
            self.assertIn("Owner", bridge.sent[1][1])
            self.assertNotIn("private-chat", bridge.sent[1][1])
            self.assertNotIn("123@lid", bridge.sent[1][1])
            self.assertEqual(bridge.sent[-1][1], "Chat unmuted.")

    def test_model_silent_sentinel_is_never_sent_or_stored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
            )
            gemini = StubGemini()
            gemini.reply_text = " \n[SILENT]\n "
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    headers = {"X-Webhook-Token": "webhook-secret"}
                    with self.assertLogs("app.main", level="INFO") as logs:
                        silent_response = client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": "silent-reply",
                                "chat_id": "private-chat",
                                "sender_id": "sender",
                                "text": "Question?",
                                "is_group": False,
                            },
                        )
                    gemini.reply_text = "Answer [SILENT] safely."
                    normal_response = client.post(
                        "/webhooks/whatsapp",
                        headers=headers,
                        json={
                            "message_id": "stray-silent-token",
                            "chat_id": "private-chat",
                            "sender_id": "sender",
                            "text": "Another question?",
                            "is_group": False,
                        },
                    )
                    history = client.app.state.store.history(
                        "private-chat",
                        False,
                        None,
                    )

            self.assertEqual(silent_response.json(), {"status": "accepted"})
            self.assertEqual(normal_response.json(), {"status": "accepted"})
            self.assertIn("reason=model_silent", "\n".join(logs.output))
            self.assertEqual(
                bridge.sent,
                [("private-chat", "Answer safely")],
            )
            self.assertEqual(
                [item for item in history if item["role"] == "assistant"],
                [{"role": "assistant", "content": "Answer safely"}],
            )
            self.assertNotIn("[SILENT]", str(history))

    def test_muted_group_only_unmutes_for_owner_mention_or_reply_to_bot(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                owner_numbers="123@lid",
            )
            gemini = StubGemini()
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    headers = {"X-Webhook-Token": "webhook-secret"}

                    def post(
                        message_id: str,
                        sender_id: str,
                        text: str,
                        **extra_fields: object,
                    ) -> httpx.Response:
                        return client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "group@g.us",
                                "sender_id": sender_id,
                                "text": text,
                                "is_group": True,
                                **extra_fields,
                            },
                        )

                    post("mute-group-mention", "123@lid", "/mute")
                    non_owner_mention = post(
                        "non-owner-group-mention",
                        "other@s.whatsapp.net",
                        "@Bot help",
                        is_mentioned=True,
                        mentioned_jids=["bot@s.whatsapp.net"],
                        bot_jids=["bot@s.whatsapp.net"],
                    )
                    owner_mention = post(
                        "owner-group-mention",
                        "123@lid",
                        "@Bot help",
                        is_mentioned=True,
                        mentioned_jids=["bot@s.whatsapp.net"],
                        bot_jids=["bot@s.whatsapp.net"],
                    )
                    post("mute-group-reply", "123@lid", "/mute")
                    owner_reply = post(
                        "owner-group-reply",
                        "123@lid",
                        "Please answer this",
                        quoted_message_id="bot-message",
                        quoted_participant="bot@s.whatsapp.net",
                        bot_jids=["bot@s.whatsapp.net"],
                    )

            self.assertEqual(non_owner_mention.json(), {"status": "ignored"})
            self.assertEqual(owner_mention.json(), {"status": "accepted"})
            self.assertEqual(owner_reply.json(), {"status": "accepted"})
            self.assertEqual(len(gemini.histories), 2)
            self.assertEqual(gemini.classifier_calls, [])

    def test_group_auto_reply_uses_recent_group_context_and_skip_sends_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                punct_strip_probability=0,
            )
            gemini = StubGemini()
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    headers = {"X-Webhook-Token": "webhook-secret"}

                    for message_id, sender_id, sender_name, text in (
                        (
                            "prior-a",
                            "member-a",
                            "Alice",
                            "Alice mentioned the weekend plan",
                        ),
                        (
                            "prior-b",
                            "member-b",
                            "Bob",
                            "Bob has another idea for the trip",
                        ),
                    ):
                        response = client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "group@g.us",
                                "sender_id": sender_id,
                                "sender_name": sender_name,
                                "text": text,
                                "is_group": True,
                            },
                        )
                        self.assertEqual(response.json(), {"status": "ignored"})

                    gemini.reply_text = " \nSKIP\n "
                    with patch("app.policy.random.random", return_value=0.1):
                        response = client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": "unsolicited",
                                "chat_id": "group@g.us",
                                "sender_id": "member-c",
                                "sender_name": "Casey",
                                "text": "Casey added a longer message about the plan",
                                "is_group": True,
                            },
                        )
                    history = client.app.state.store.history(
                        "group@g.us",
                        True,
                        None,
                    )

            self.assertEqual(response.json(), {"status": "accepted"})
            self.assertEqual(
                [item["content"] for item in gemini.histories[0]],
                [
                    "Alice: Alice mentioned the weekend plan",
                    "Bob: Bob has another idea for the trip",
                    "Casey: Casey added a longer message about the plan",
                ],
            )
            self.assertEqual(bridge.sent, [])
            self.assertFalse(any(item["role"] == "assistant" for item in history))
            self.assertEqual(gemini.classifier_calls, [])

    def test_group_active_window_and_autoreply_commands_are_per_group(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "messages.db")
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=path,
                owner_numbers="123@lid",
            )
            gemini = StubGemini()
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    headers = {"X-Webhook-Token": "webhook-secret"}

                    def post(
                        message_id: str,
                        sender_id: str,
                        text: str,
                        chat_id: str = "group@g.us",
                    ) -> httpx.Response:
                        return client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": chat_id,
                                "sender_id": sender_id,
                                "text": text,
                                "is_group": True,
                            },
                        )

                    first = post(
                        "first-trigger",
                        "member-a",
                        "جمبلياص صباح الخير",
                    )
                    active_short_message = post(
                        "active-short",
                        "member-b",
                        "ok",
                    )
                    disabled = post("autoreply-off", "123@lid", "/autoreply off")
                    status = post("status", "123@lid", "/status")
                    usage = post("usage", "123@lid", "/usage")
                    reply_while_off = post(
                        "explicit-while-off",
                        "member-c",
                        "جمبلياص ممكن تساعد؟",
                    )

                reopened = MessageStore(path)
                state = reopened.get_group_reply_state(
                    "group@g.us",
                    datetime.now(timezone.utc) - timedelta(hours=1),
                )

            self.assertEqual(first.json(), {"status": "accepted"})
            self.assertEqual(active_short_message.json(), {"status": "accepted"})
            self.assertEqual(disabled.json(), {"status": "command"})
            self.assertEqual(status.json(), {"status": "command"})
            self.assertEqual(usage.json(), {"status": "command"})
            self.assertIn("Group auto-reply (this group): off", bridge.sent[3][1])
            self.assertIn("Group auto-reply (this group): off", bridge.sent[4][1])
            self.assertEqual(reply_while_off.json(), {"status": "accepted"})
            self.assertFalse(state["auto_reply_enabled"])
            self.assertEqual(len(gemini.histories), 3)
            self.assertEqual(gemini.classifier_calls, [])

    def test_successful_unsolicited_reply_updates_hourly_state(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                punct_strip_probability=0,
            )
            gemini = StubGemini()
            gemini.reply_text = "Useful thought."
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
                patch("app.policy.random.random", return_value=0.1),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "auto-reply-event",
                            "chat_id": "group@g.us",
                            "sender_id": "member",
                            "text": "The group has been discussing a useful topic",
                            "is_group": True,
                        },
                    )
                    state = client.app.state.store.get_group_reply_state(
                        "group@g.us",
                        datetime.now(timezone.utc) - timedelta(hours=1),
                    )

            self.assertEqual(response.json(), {"status": "accepted"})
            self.assertEqual(bridge.sent, [("group@g.us", "Useful thought")])
            self.assertEqual(state["auto_replies_last_hour"], 1)
            self.assertIsNotNone(state["active_until"])

    def test_private_reply_is_cleaned_before_send_and_history_storage(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                punct_strip_probability=0,
            )
            gemini = StubGemini()
            gemini.reply_text = "First sentence. Second??"
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "punctuation-reply",
                            "chat_id": "private-chat",
                            "sender_id": "sender",
                            "text": "What do you think?",
                            "is_group": False,
                        },
                    )
                    history = client.app.state.store.history(
                        "private-chat",
                        False,
                        None,
                    )

            self.assertEqual(response.json(), {"status": "accepted"})
            self.assertEqual(bridge.sent, [("private-chat", "First sentence\nSecond?")])
            self.assertEqual(
                [item["content"] for item in history if item["role"] == "assistant"],
                ["First sentence\nSecond?"],
            )

    def test_trailing_mark_stripping_uses_configured_probability(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "messages.db"),
                punct_strip_probability=0.7,
            )
            gemini = StubGemini()
            bridge = StubBridge()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge", return_value=bridge),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    with patch("app.main.random.random", return_value=0.69):
                        stripped = client.post(
                            "/webhooks/whatsapp",
                            headers={"X-Webhook-Token": "webhook-secret"},
                            json={
                                "message_id": "strip-mark",
                                "chat_id": "private-chat",
                                "sender_id": "sender",
                                "text": "Question?",
                                "is_group": False,
                            },
                        )
                    gemini.reply_text = "Sure!"
                    with patch("app.main.random.random", return_value=0.7):
                        kept = client.post(
                            "/webhooks/whatsapp",
                            headers={"X-Webhook-Token": "webhook-secret"},
                            json={
                                "message_id": "keep-mark",
                                "chat_id": "private-chat",
                                "sender_id": "sender",
                                "text": "Another question?",
                                "is_group": False,
                            },
                        )

            self.assertEqual(stripped.json(), {"status": "accepted"})
            self.assertEqual(kept.json(), {"status": "accepted"})
            self.assertEqual(
                bridge.sent,
                [("private-chat", "تمام يا صاحبي"), ("private-chat", "Sure!")],
            )


if __name__ == "__main__":
    unittest.main()
