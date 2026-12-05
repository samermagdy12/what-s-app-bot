import tempfile
import unittest
from pathlib import Path

from app.commands import (
    HELP_TEXT,
    NOT_OWNER_REPLY_INTERVAL_SECONDS,
    NOT_OWNER_TEXT,
    NotOwnerReplyThrottle,
    is_owner,
    parse_command,
    whoami_response,
)
from app.database import MessageStore


class CommandParsingTests(unittest.TestCase):
    def test_command_parser_requires_a_leading_slash(self) -> None:
        self.assertIsNone(parse_command("hello /help"))
        self.assertIsNone(parse_command("hello"))
        command = parse_command("  /MODEL gemini-3.8-flash ")
        self.assertIsNotNone(command)
        self.assertEqual(command.name, "model")
        self.assertEqual(command.arguments, ("gemini-3.8-flash",))

    def test_owner_matching_uses_phone_jid_alias_not_message_text(self) -> None:
        self.assertTrue(
            is_owner(
                [
                    "123456789@lid",
                    "15551234567:4@s.whatsapp.net",
                ],
                "+1 (555) 123-4567",
            )
        )
        self.assertFalse(
            is_owner(["123456789@lid"], "+1 (555) 123-4567")
        )
        self.assertFalse(
            is_owner(["other@s.whatsapp.net"], "+1 (555) 123-4567")
        )

    def test_whoami_reports_only_phone_and_lid_jids(self) -> None:
        self.assertEqual(
            whoami_response(
                [
                    "15551234567:4@s.whatsapp.net",
                    "123456789@lid",
                    "group@g.us",
                ]
            ),
            "Phone JID: 15551234567@s.whatsapp.net\nLID JID: 123456789@lid",
        )

    def test_command_help_text_and_non_owner_text_are_english(self) -> None:
        self.assertIn("Available commands (owner only, except /help):", HELP_TEXT)
        self.assertIn("/usage [today|week|all]", HELP_TEXT)
        self.assertEqual(NOT_OWNER_TEXT, "Only the owner can use this command.")
        self.assertFalse(any("\u0600" <= character <= "\u06ff" for character in HELP_TEXT))
        self.assertFalse(any("\u0600" <= character <= "\u06ff" for character in NOT_OWNER_TEXT))

    def test_non_owner_reply_throttle_uses_all_sender_aliases(self) -> None:
        throttle = NotOwnerReplyThrottle()
        sender_ids = ["15551234567:2@s.whatsapp.net", "123456789@lid"]

        self.assertTrue(throttle.allow(sender_ids, 100.0))
        self.assertFalse(throttle.allow(["123456789@lid"], 100.0 + 30))
        self.assertTrue(
            throttle.allow(
                ["123456789@lid"],
                100.0 + NOT_OWNER_REPLY_INTERVAL_SECONDS,
            )
        )


class RuntimeStoreTests(unittest.TestCase):
    def test_settings_persist_and_usage_is_aggregated_without_raw_chat_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "runtime.db")
            store = MessageStore(path)
            store.set_setting("gemini_model", "gemini-3.8-flash")
            store.set_setting("paused", "true")
            self.assertEqual(store.get_setting("gemini_model"), "gemini-3.8-flash")
            self.assertEqual(store.get_setting("paused"), "true")
            self.assertIsNone(store.get_setting("missing"))

            private_chat = "15551234567@s.whatsapp.net"
            group_chat = "private-group@g.us"
            store.record_usage(
                kind="reply",
                model="gemini-3.8-flash",
                prompt_tokens=10,
                completion_tokens=4,
                thinking_tokens=2,
                chat_ref=store.hash_chat_ref(private_chat),
            )
            store.record_usage(
                kind="sticker",
                model="gemini-3.8-flash",
                prompt_tokens=5,
                completion_tokens=3,
                thinking_tokens=0,
                chat_ref=store.hash_chat_ref(group_chat),
            )
            store.record_usage(
                kind="classifier",
                model="gemini-3.5-flash-lite",
                prompt_tokens=5,
                completion_tokens=1,
                thinking_tokens=0,
                chat_ref=store.hash_chat_ref(private_chat),
            )

            summary = store.usage_summary("all")
            self.assertEqual(summary["total"]["calls"], 3)
            self.assertEqual(summary["total"]["prompt_tokens"], 20)
            self.assertEqual(
                {row["kind"]: row["calls"] for row in summary["by_kind"]},
                {"classifier": 1, "reply": 1, "sticker": 1},
            )
            self.assertEqual(
                {row["model"]: row["calls"] for row in summary["by_model"]},
                {"gemini-3.5-flash-lite": 1, "gemini-3.8-flash": 2},
            )
            self.assertEqual(summary["top_chats"][0]["chat_ref"], store.hash_chat_ref(private_chat))
            self.assertNotIn(private_chat, str(summary["top_chats"]))


if __name__ == "__main__":
    unittest.main()
