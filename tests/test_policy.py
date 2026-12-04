import unittest
import tempfile
from pathlib import Path

from app.database import MessageStore
from app.policy import should_reply


class ReplyPolicyTests(unittest.TestCase):
    def test_group_requires_mention_or_reply(self) -> None:
        self.assertFalse(
            should_reply("عاملين ايه يا جماعة", is_group=True, is_mentioned=False, is_reply_to_bot=False)
        )
        self.assertTrue(
            should_reply("عاملين ايه", is_group=True, is_mentioned=True, is_reply_to_bot=False)
        )
        self.assertTrue(
            should_reply("تمام", is_group=True, is_mentioned=False, is_reply_to_bot=True)
        )

    def test_private_chat_requires_direct_signal(self) -> None:
        self.assertFalse(
            should_reply("الجو حر النهاردة", is_group=False, is_mentioned=False, is_reply_to_bot=False)
        )
        self.assertTrue(
            should_reply("هو الجو عامل ايه؟", is_group=False, is_mentioned=False, is_reply_to_bot=False)
        )
        self.assertTrue(
            should_reply("يا بوت صباح الخير", is_group=False, is_mentioned=False, is_reply_to_bot=False)
        )
        self.assertTrue(
            should_reply(
                "يا مساعد صباح الخير",
                is_group=False,
                is_mentioned=False,
                is_reply_to_bot=False,
                bot_name="مساعد",
            )
        )

    def test_empty_message_is_ignored(self) -> None:
        self.assertFalse(
            should_reply("  ", is_group=False, is_mentioned=True, is_reply_to_bot=False)
        )


class MessageStoreTests(unittest.TestCase):
    def test_pending_message_is_available_for_retry_and_memories_are_separate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "messages.db"))
            inbound = {
                "message_id": "inbound-1",
                "chat_id": "same-jid",
                "sender_id": "person",
                "sender_name": "سارة",
                "text": "يا بوت، عامل ايه؟",
                "is_group": True,
            }
            self.assertTrue(store.save_incoming(inbound))
            self.assertEqual(
                store.history("same-jid", True, 10, pending_message_id="inbound-1"),
                [{"role": "user", "content": "سارة: يا بوت، عامل ايه؟"}],
            )
            self.assertEqual(store.history("same-jid", False, 10), [])

            store.mark_processed("inbound-1")
            store.add_assistant_message("same-jid", True, "تمام!")
            self.assertEqual(
                [item["content"] for item in store.history("same-jid", True, 10)],
                ["سارة: يا بوت، عامل ايه؟", "تمام!"],
            )
            self.assertEqual(store.history("same-jid", False, 10), [])


if __name__ == "__main__":
    unittest.main()
