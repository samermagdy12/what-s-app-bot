import asyncio
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from app.config import Settings
from app.database import MessageStore
from app.gemini import filter_sensitive_facts
from app.models import IncomingMessage


class MemoryDatabaseTests(unittest.TestCase):
    def test_owner_flag_survives_history_reads_and_legacy_rows_default_to_false(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "memory.db")
            store = MessageStore(path)
            store.save_incoming(
                {
                    "message_id": "owner-message",
                    "chat_id": "private-chat",
                    "sender_id": "owner",
                    "text": "Remember this preference.",
                    "is_group": False,
                    "is_owner": True,
                }
            )
            store.mark_processed("owner-message")
            store.save_incoming(
                {
                    "message_id": "later-message",
                    "chat_id": "private-chat",
                    "sender_id": "other",
                    "text": "A later question.",
                    "is_group": False,
                }
            )
            store.mark_processed("later-message")

            self.assertEqual(
                store.history("private-chat", False, None),
                [
                    {
                        "role": "user",
                        "content": "[OWNER] Remember this preference.",
                    },
                    {"role": "user", "content": "A later question."},
                ],
            )

            legacy_path = str(Path(directory) / "legacy.db")
            connection = sqlite3.connect(legacy_path)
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
                        message_id, chat_id, is_group, sender_id, role,
                        content, created_at, processed
                    ) VALUES ('legacy-message', 'legacy-chat', 0, 'member',
                        'user', 'Old content', 'legacy timestamp', 1)
                    """
                )
                connection.commit()
            finally:
                connection.close()
            migrated_store = MessageStore(legacy_path)
            self.assertEqual(
                migrated_store.history("legacy-chat", False, None),
                [{"role": "user", "content": "Old content"}],
            )

    def test_summary_and_facts_are_isolated_per_private_and_group_chat(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "memory.db"))
            store.save_chat_summary("private-chat", "Private summary.", "private-1")
            store.save_chat_summary("group@g.us", "Group summary.", "group-1")
            store.replace_chat_facts("private-chat", ["Private preference"])
            store.replace_chat_facts("group@g.us", ["Group agreement"])

            self.assertEqual(
                store.get_chat_summary("private-chat")["summary"],
                "Private summary.",
            )
            self.assertEqual(
                store.get_chat_summary("group@g.us")["summary"],
                "Group summary.",
            )
            self.assertEqual(
                [fact["fact"] for fact in store.get_chat_facts("private-chat")],
                ["Private preference"],
            )
            self.assertEqual(
                [fact["fact"] for fact in store.get_chat_facts("group@g.us")],
                ["Group agreement"],
            )

    def test_fact_replacement_deduplicates_and_caps_at_requested_limit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "memory.db"))
            store.replace_chat_facts(
                "chat",
                ["  Likes tea  ", "likes   TEA", *[f"Fact {i}" for i in range(45)]],
                limit=40,
            )
            facts = store.get_chat_facts("chat")

            self.assertEqual(len(facts), 40)
            self.assertEqual(facts[0]["fact"], "Likes tea")
            self.assertEqual(
                sum(str(fact["fact"]).casefold() == "likes tea" for fact in facts),
                1,
            )

    def test_user_message_counts_can_be_bounded_for_background_cadence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "memory.db"))
            for index in range(16):
                message_id = f"user-{index}"
                store.save_incoming(
                    {
                        "message_id": message_id,
                        "chat_id": "chat",
                        "sender_id": "sender",
                        "text": f"Message {index}",
                        "is_group": False,
                    }
                )
                store.mark_processed(message_id)

            self.assertEqual(store.count_user_messages("chat", "user-14"), 15)
            self.assertEqual(
                [
                    record["message_id"]
                    for record in store.memory_records(
                        "chat",
                        False,
                        through_message_id="user-14",
                    )
                ],
                [f"user-{index}" for index in range(15)],
            )

    def test_sensitive_and_non_retainable_facts_are_filtered(self) -> None:
        self.assertEqual(
            filter_sensitive_facts(
                [
                    "Prefers morning calls",
                    "API key is abc",
                    "National ID number",
                    "Health diagnosis is private",
                    "Credit card details",
                    "Has diabetes",
                    "Do not remember this detail",
                    "كلمة السر الخاصة بالحساب",
                    "معلومة طلب الشخص ما تتحفظش",
                    "owner@s.whatsapp.net",
                ]
            ),
            ["Prefers morning calls"],
        )

    def test_chat_mutes_persist_expire_and_list_only_safe_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "memory.db")
            store = MessageStore(path)
            now = datetime.now(timezone.utc)
            store.set_chat_mute("person@s.whatsapp.net", False, "Alice", None)
            store.set_chat_mute(
                "group@g.us",
                True,
                "Owner display name",
                now + timedelta(minutes=5),
            )

            reopened = MessageStore(path)
            self.assertTrue(reopened.is_chat_muted("person@s.whatsapp.net", now))
            self.assertTrue(reopened.is_chat_muted("group@g.us", now))
            self.assertFalse(
                reopened.is_chat_muted(
                    "group@g.us",
                    now + timedelta(minutes=6),
                )
            )
            self.assertEqual(
                reopened.list_muted_chat_labels(now),
                ["Alice"],
            )
            self.assertNotIn(
                "person@s.whatsapp.net",
                str(reopened.list_muted_chat_labels(now)),
            )
            reopened.unmute_chat("person@s.whatsapp.net")
            self.assertFalse(reopened.is_chat_muted("person@s.whatsapp.net", now))

    def test_group_auto_reply_state_persists_window_setting_and_hourly_events(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "memory.db")
            store = MessageStore(path)
            store.add_assistant_message(
                "group@g.us",
                True,
                "A group reply",
                active_window_seconds=180,
                unsolicited=True,
            )
            store.set_group_auto_reply_enabled("group@g.us", False)

            reopened = MessageStore(path)
            state = reopened.get_group_reply_state(
                "group@g.us",
                datetime.now(timezone.utc) - timedelta(hours=1),
            )

            self.assertFalse(state["auto_reply_enabled"])
            self.assertIsNotNone(state["last_bot_message_at"])
            self.assertIsNotNone(state["active_until"])
            self.assertEqual(state["auto_replies_last_hour"], 1)
            other_state = reopened.get_group_reply_state(
                "another-group@g.us",
                datetime.now(timezone.utc) - timedelta(hours=1),
            )
            self.assertTrue(other_state["auto_reply_enabled"])
            self.assertEqual(other_state["auto_replies_last_hour"], 0)

    def test_group_auto_reply_state_backfills_last_reply_from_existing_messages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "memory.db"))
            store.add_assistant_message("group@g.us", True, "Legacy reply")
            connection = sqlite3.connect(store.path)
            try:
                connection.execute(
                    "DELETE FROM group_reply_state WHERE chat_id = ?",
                    ("group@g.us",),
                )
                connection.commit()
            finally:
                connection.close()
            state = store.get_group_reply_state(
                "group@g.us",
                datetime.now(timezone.utc) - timedelta(hours=1),
                active_window_seconds=180,
            )

            self.assertIsNotNone(state["last_bot_message_at"])
            self.assertIsNotNone(state["active_until"])


class MemoryGemini:
    def __init__(self) -> None:
        self.summary_calls = 0

    async def summarize_chat(
        self,
        messages: list[dict[str, str]],
        previous_summary: str,
        *,
        is_group: bool,
        chat_ref: str,
    ) -> str:
        self.summary_calls += 1
        await asyncio.sleep(0.01)
        return "A concise summary."

    async def extract_chat_facts(
        self,
        messages: list[dict[str, str]],
        existing_facts: list[str],
        *,
        is_group: bool,
        chat_ref: str,
    ) -> list[str]:
        return []


class MemoryMaintenanceTests(unittest.TestCase):
    def test_summary_trigger_and_per_chat_lock_avoid_duplicate_summaries(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                gemini_api_key="test-key",
                webhook_token="webhook-secret",
                bridge_token="bridge-secret",
                database_path=str(Path(directory) / "memory.db"),
                history_token_budget=1,
                summary_trigger_messages=1,
                fact_extract_every_n_messages=100,
            )
            gemini = MemoryGemini()
            with (
                patch("app.main.GeminiClient", return_value=gemini),
                patch("app.main.WhatsAppBridge"),
            ):
                from app.main import create_app

                application = create_app(settings)

            store = application.state.store
            for index in range(2):
                message_id = f"user-{index}"
                store.save_incoming(
                    {
                        "message_id": message_id,
                        "chat_id": "private-chat",
                        "sender_id": "sender",
                        "text": f"Message {index}",
                        "is_group": False,
                    }
                )
                store.mark_processed(message_id)
                store.add_assistant_message(
                    "private-chat",
                    False,
                    f"Reply {index}",
                )

            incoming = IncomingMessage(
                message_id="user-1",
                chat_id="private-chat",
                sender_id="sender",
                text="Message 1",
                is_group=False,
            )

            async def run_maintenance() -> None:
                await asyncio.gather(
                    application.state.maintain_chat_memory(incoming),
                    application.state.maintain_chat_memory(incoming),
                )

            asyncio.run(run_maintenance())

            self.assertEqual(gemini.summary_calls, 1)
            summary = store.get_chat_summary("private-chat")
            self.assertEqual(summary["summary"], "A concise summary.")
            self.assertTrue(
                summary["last_message_id"].startswith("assistant:private-chat:")
            )


if __name__ == "__main__":
    unittest.main()
