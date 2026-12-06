import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.config import Settings
from app.contacts import sanitize_contact_name
from app.database import MessageStore


class ContactGemini:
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


class ContactBridge:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    async def send(
        self,
        chat_id: str,
        text: str,
        reply_to_message_id: str | None = None,
    ) -> None:
        self.sent.append((chat_id, text))


class ContactTests(unittest.TestCase):
    def test_name_sanitization_strips_controls_brackets_and_reserved_markers(self) -> None:
        self.assertEqual(
            sanitize_contact_name("[Alice]\nSmith\x00"),
            "Alice Smith",
        )
        self.assertEqual(sanitize_contact_name("A" * 40), "A" * 30)
        for invalid_name in ("", "OWNER friend", "Silent Bob", "skip this"):
            with self.subTest(invalid_name=invalid_name):
                with self.assertRaises(ValueError):
                    sanitize_contact_name(invalid_name)

    def test_existing_database_migration_adds_contacts_and_identity_columns(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "legacy.db")
            connection = sqlite3.connect(path)
            try:
                connection.execute(
                    """
                    CREATE TABLE messages (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        message_id TEXT NOT NULL UNIQUE,
                        chat_id TEXT NOT NULL,
                        is_group INTEGER NOT NULL,
                        sender_id TEXT NOT NULL,
                        role TEXT NOT NULL,
                        content TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        processed INTEGER NOT NULL DEFAULT 1
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT INTO messages (
                        message_id, chat_id, is_group, sender_id, role, content,
                        created_at, processed
                    ) VALUES (
                        'legacy-message', 'legacy-chat', 0,
                        '1234567:4@s.whatsapp.net', 'user', 'Old message',
                        'legacy timestamp', 1
                    )
                    """
                )
                connection.commit()
            finally:
                connection.close()
            store = MessageStore(path)
            store.save_contact("1234567@s.whatsapp.net", None, "Alice")

            reopened = MessageStore(path)
            contacts = reopened.list_contacts()
            self.assertEqual(
                contacts,
                [{"name": "Alice", "last_four": "4567"}],
            )
            self.assertEqual(
                reopened.history("legacy-chat", False, None),
                [{"role": "user", "content": "[Alice] Old message"}],
            )
            with reopened._connect() as connection:
                message_columns = {
                    row["name"]
                    for row in connection.execute("PRAGMA table_info(messages)")
                }
                index_names = {
                    row["name"]
                    for row in connection.execute("PRAGMA index_list(contacts)")
                }
            self.assertIn("sender_jid", message_columns)
            self.assertIn("sender_lid", message_columns)
            self.assertIn("quoted_stanza_id", message_columns)
            self.assertIn("quoted_text", message_columns)
            self.assertIn("idx_contacts_jid", index_names)
            self.assertIn("idx_contacts_lid", index_names)
            self.assertIn("idx_contacts_username", index_names)

    def test_owner_can_save_contact_by_reply_and_list_only_masked_number(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                owner_numbers="7654321",
                database_path=str(Path(directory) / "contacts.db"),
                enable_typing_indicator=False,
            )
            bridge = ContactBridge()
            with patch("app.main.WhatsAppBridge", return_value=bridge):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "name-by-reply",
                            "chat_id": "group@g.us",
                            "sender_id": "7654321@s.whatsapp.net",
                            "sender_ids": ["7654321@s.whatsapp.net"],
                            "text": "/name Alice Smith",
                            "is_group": True,
                            "quoted_sender_jid": "1234567@s.whatsapp.net",
                            "quoted_sender_lid": "98765@lid",
                        },
                    )
                    contacts_response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "list-contacts",
                            "chat_id": "private-chat",
                            "sender_id": "7654321@s.whatsapp.net",
                            "sender_ids": ["7654321@s.whatsapp.net"],
                            "text": "/contacts",
                            "is_group": False,
                        },
                    )
                    forget_response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "forget-contact",
                            "chat_id": "private-chat",
                            "sender_id": "7654321@s.whatsapp.net",
                            "sender_ids": ["7654321@s.whatsapp.net"],
                            "text": "/forget Alice Smith",
                            "is_group": False,
                        },
                    )
                    remaining_contacts = client.app.state.store.list_contacts()
                    command_history = (
                        client.app.state.store.history("group@g.us", True, None)
                        + client.app.state.store.history(
                            "private-chat",
                            False,
                            None,
                        )
                    )

            self.assertEqual(response.json(), {"status": "command"})
            self.assertEqual(contacts_response.json(), {"status": "command"})
            self.assertEqual(forget_response.json(), {"status": "command"})
            self.assertEqual(bridge.sent[0][1], "Contact saved.")
            self.assertIn("Alice Smith - ****4567", bridge.sent[1][1])
            self.assertNotIn("1234567", bridge.sent[1][1])
            self.assertEqual(remaining_contacts, [])
            self.assertEqual(command_history, [])

    def test_owner_can_save_by_number_and_update_existing_contact_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                owner_numbers="7654321",
                database_path=str(Path(directory) / "contacts.db"),
                enable_typing_indicator=False,
            )
            bridge = ContactBridge()
            with patch("app.main.WhatsAppBridge", return_value=bridge):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    headers = {"X-Webhook-Token": "webhook-secret"}
                    for message_id, text in (
                        ("save-number", "/name 123 4567 Jane Doe"),
                        ("update-name", "/name 123 4567 Janet Doe"),
                    ):
                        response = client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": message_id,
                                "chat_id": "private-chat",
                                "sender_id": "7654321@s.whatsapp.net",
                                "text": text,
                                "is_group": False,
                            },
                        )
                        self.assertEqual(response.json(), {"status": "command"})
                    contacts = client.app.state.store.list_contacts()

            self.assertEqual(
                contacts,
                [{"name": "Janet Doe", "last_four": "4567"}],
            )

    def test_incoming_jid_and_new_lid_link_to_saved_contact(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "contacts.db"))
            store.save_contact("1234567@s.whatsapp.net", None, "Alice")
            store.save_incoming(
                {
                    "message_id": "incoming-contact",
                    "chat_id": "private-chat",
                    "sender_id": "1234567@s.whatsapp.net",
                    "sender_jid": "1234567@s.whatsapp.net",
                    "sender_lid": "98765@lid",
                    "text": "Hello",
                    "is_group": False,
                }
            )
            store.mark_processed("incoming-contact")
            store.save_incoming(
                {
                    "message_id": "rotated-contact",
                    "chat_id": "private-chat",
                    "sender_id": "7654321@s.whatsapp.net",
                    "sender_jid": "7654321@s.whatsapp.net",
                    "sender_lid": "98765@lid",
                    "text": "From a new phone",
                    "is_group": False,
                }
            )
            store.mark_processed("rotated-contact")

            self.assertEqual(
                store.list_contacts(),
                [{"name": "Alice", "last_four": "4321"}],
            )
            self.assertEqual(
                store.history("private-chat", False, None),
                [
                    {"role": "user", "content": "[Alice] Hello"},
                    {"role": "user", "content": "[Alice] From a new phone"},
                ],
            )

    def test_contact_labels_apply_to_current_and_history_group_messages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "contacts.db"),
                enable_typing_indicator=False,
                quote_replies="off",
            )
            bridge = ContactBridge()
            gemini = ContactGemini()
            with (
                patch("app.main.WhatsAppBridge", return_value=bridge),
                patch("app.main.GeminiClient", return_value=gemini),
            ):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    store = client.app.state.store
                    store.save_incoming(
                        {
                            "message_id": "old-group-message",
                            "chat_id": "group@g.us",
                            "sender_id": "1234567@s.whatsapp.net",
                            "sender_jid": "1234567@s.whatsapp.net",
                            "sender_lid": "98765@lid",
                            "sender_name": "Old display",
                            "text": "Earlier context",
                            "is_group": True,
                        }
                    )
                    store.mark_processed("old-group-message")
                    store.save_contact(
                        "1234567@s.whatsapp.net",
                        "98765@lid",
                        "Alice",
                    )
                    response = client.post(
                        "/webhooks/whatsapp",
                        headers={"X-Webhook-Token": "webhook-secret"},
                        json={
                            "message_id": "current-group-message",
                            "chat_id": "group@g.us",
                            "sender_id": "1234567@s.whatsapp.net",
                            "sender_ids": [
                                "1234567@s.whatsapp.net",
                                "98765@lid",
                            ],
                            "sender_jid": "1234567@s.whatsapp.net",
                            "sender_lid": "98765@lid",
                            "sender_name": "Current display",
                            "text": "جمبلياص, what do you think?",
                            "is_group": True,
                            "is_mentioned": True,
                        },
                    )

            self.assertEqual(response.json(), {"status": "accepted"})
            self.assertEqual(
                [item["content"] for item in gemini.histories[0]],
                [
                    "[Alice] Earlier context",
                    "[Alice] جمبلياص, what do you think?",
                ],
            )

    def test_owner_label_takes_precedence_over_contact_name(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "contacts.db"))
            store.save_contact("1234567@s.whatsapp.net", None, "Alice")
            store.save_incoming(
                {
                    "message_id": "owner-message",
                    "chat_id": "private-chat",
                    "sender_id": "1234567@s.whatsapp.net",
                    "sender_jid": "1234567@s.whatsapp.net",
                    "text": "Owner text",
                    "is_owner": True,
                    "is_group": False,
                }
            )
            store.mark_processed("owner-message")

            self.assertEqual(
                store.history("private-chat", False, None),
                [{"role": "user", "content": "[OWNER] Owner text"}],
            )

    def test_non_owner_contact_commands_are_silent(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                owner_numbers="7654321",
                database_path=str(Path(directory) / "contacts.db"),
                enable_typing_indicator=False,
            )
            bridge = ContactBridge()
            with patch("app.main.WhatsAppBridge", return_value=bridge):
                from app.main import create_app

                with TestClient(create_app(settings)) as client:
                    headers = {"X-Webhook-Token": "webhook-secret"}
                    for index, text in enumerate(
                        (
                            "/name 1234567 Alice",
                            "/contacts",
                            "/forget Alice",
                        )
                    ):
                        response = client.post(
                            "/webhooks/whatsapp",
                            headers=headers,
                            json={
                                "message_id": f"non-owner-contact-{index}",
                                "chat_id": "private-chat",
                                "sender_id": "8888888@s.whatsapp.net",
                                "text": text,
                                "is_group": False,
                            },
                        )
                        self.assertEqual(response.json(), {"status": "ignored"})
                    contacts = client.app.state.store.list_contacts()

            self.assertEqual(bridge.sent, [])
            self.assertEqual(contacts, [])


if __name__ == "__main__":
    unittest.main()
