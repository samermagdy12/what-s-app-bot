import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from app.config import Settings
from app.database import MessageStore
from app.policy import (
    GroupMessageContext,
    GroupReplyState,
    ReplyStatus,
    has_explicit_group_signal,
    is_conversation_active,
    is_short_filler,
    is_stop_phrase,
    parse_stop_duration_minutes,
    should_consider_reply,
    should_quote_reply,
    should_reply,
)


class ReplyPolicyTests(unittest.TestCase):
    def test_active_conversation_window_defaults_to_ten_minutes(self) -> None:
        self.assertEqual(
            Settings(_env_file=None).active_conversation_minutes,
            10,
        )
        self.assertTrue(Settings(_env_file=None).enable_typing_indicator)
        self.assertEqual(Settings(_env_file=None).quote_replies, "all")

    def test_group_reply_limit_defaults_to_disabled(self) -> None:
        settings = Settings(_env_file=None)
        self.assertEqual(settings.group_max_replies, 0)
        self.assertEqual(settings.group_window_minutes, 10)
        self.assertEqual(settings.active_window_seconds, 180)
        self.assertEqual(settings.group_cooldown_seconds, 120)
        self.assertEqual(settings.auto_reply_window_seconds, 3600)
        self.assertEqual(settings.auto_reply_min_message_chars, 15)
        self.assertEqual(settings.auto_reply_history_limit, 10)
        self.assertEqual(settings.max_auto_replies_per_hour, 6)
        self.assertEqual(settings.auto_reply_probability, 0.25)
        self.assertEqual(settings.punct_strip_probability, 0.7)
        self.assertEqual(settings.mute_default_minutes, 0)
        self.assertTrue(settings.group_ai_intent_check)
        self.assertEqual(settings.history_token_budget, 6000)
        self.assertEqual(settings.group_history_token_budget, 4000)

    def test_empty_group_reply_limit_disables_rate_limit(self) -> None:
        with patch.dict(os.environ, {"GROUP_MAX_REPLIES": ""}):
            settings = Settings(_env_file=None)
        self.assertEqual(settings.group_max_replies, 0)

    def test_empty_thinking_budget_uses_model_default(self) -> None:
        with patch.dict(os.environ, {"GEMINI_THINKING_BUDGET": ""}):
            settings = Settings(_env_file=None)
        self.assertIsNone(settings.gemini_thinking_budget)

    def test_quote_mode_selects_group_and_conditional_private_quotes(self) -> None:
        self.assertTrue(
            should_quote_reply(is_group=True, quote_mode="groups")
        )
        self.assertFalse(
            should_quote_reply(
                is_group=False,
                quote_mode="groups",
                private_conversation_needs_quote=True,
            )
        )
        self.assertFalse(
            should_quote_reply(
                is_group=False,
                quote_mode="all",
                private_conversation_needs_quote=False,
            )
        )
        self.assertTrue(
            should_quote_reply(
                is_group=False,
                quote_mode="all",
                private_conversation_needs_quote=True,
            )
        )
        self.assertFalse(
            should_quote_reply(is_group=True, quote_mode="off")
        )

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
        self.assertFalse(
            should_reply(
                "عاملين ايه يا جماعة",
                is_group=True,
                is_mentioned=False,
                is_reply_to_bot=False,
                conversation_active=True,
            )
        )

    def test_group_replies_when_bot_name_appears_anywhere(self) -> None:
        for text in (
            "جمبلياص صباح الخير",
            "يا جماعة جمبلياص ممكن تساعدنا؟",
            "ممكن تساعدنا يا جمبلياص",
        ):
            with self.subTest(text=text):
                self.assertTrue(
                    should_reply(
                        text,
                        is_group=True,
                        is_mentioned=False,
                        is_reply_to_bot=False,
                        bot_name="جمبلياص",
                    )
                )

    def test_group_bot_name_matching_normalizes_arabic_spelling(self) -> None:
        self.assertTrue(
            should_reply(
                "يا آحـمَدِيَه، عاملين ايه؟",
                is_group=True,
                is_mentioned=False,
                is_reply_to_bot=False,
                bot_name="إِحْمَدَىة",
            )
        )

    def test_group_auto_reply_always_considers_explicit_signals_and_owner(self) -> None:
        state = GroupReplyState(
            last_bot_message_at=None,
            active_until=None,
            auto_reply_enabled=False,
            auto_replies_last_hour=10,
            now=datetime.now(timezone.utc),
            cooldown_seconds=120,
            min_message_chars=15,
            max_auto_replies_per_hour=6,
            probability=0,
        )
        messages = (
            GroupMessageContext("Hi", "جمبلياص", is_mentioned=True),
            GroupMessageContext("Hi", "جمبلياص", is_reply_to_bot=True),
            GroupMessageContext("Hi", "جمبلياص", is_owner=True),
            GroupMessageContext("يا جمبلياص", "جمبلياص"),
        )
        for message in messages:
            with self.subTest(message=message):
                self.assertTrue(has_explicit_group_signal(message))
                self.assertTrue(should_consider_reply(message, state))

    def test_group_auto_reply_uses_active_window_before_random_filters(self) -> None:
        now = datetime.now(timezone.utc)
        message = GroupMessageContext(
            "ok",
            "جمبلياص",
            is_sticker=True,
            is_filler=True,
        )
        state = GroupReplyState(
            last_bot_message_at=now,
            active_until=now + timedelta(seconds=1),
            auto_reply_enabled=False,
            auto_replies_last_hour=6,
            now=now,
            cooldown_seconds=120,
            min_message_chars=15,
            max_auto_replies_per_hour=6,
            probability=0,
        )
        self.assertTrue(should_consider_reply(message, state))

    def test_group_random_reply_requires_all_gates_and_probability(self) -> None:
        now = datetime.now(timezone.utc)
        message = GroupMessageContext(
            "Someone shared a long update about the weekend plans",
            "جمبلياص",
        )
        eligible_state = GroupReplyState(
            last_bot_message_at=now - timedelta(seconds=121),
            active_until=now - timedelta(seconds=1),
            auto_reply_enabled=True,
            auto_replies_last_hour=5,
            now=now,
            cooldown_seconds=120,
            min_message_chars=15,
            max_auto_replies_per_hour=6,
            probability=0.25,
        )
        with patch("app.policy.random.random", return_value=0.1):
            self.assertTrue(should_consider_reply(message, eligible_state))
        with patch("app.policy.random.random", return_value=0.3):
            self.assertFalse(should_consider_reply(message, eligible_state))

        rejected_states = (
            GroupReplyState(
                last_bot_message_at=now - timedelta(seconds=10),
                active_until=None,
                auto_reply_enabled=True,
                auto_replies_last_hour=0,
                now=now,
                cooldown_seconds=120,
                min_message_chars=15,
                max_auto_replies_per_hour=6,
                probability=1,
            ),
            GroupReplyState(
                last_bot_message_at=now - timedelta(seconds=121),
                active_until=None,
                auto_reply_enabled=False,
                auto_replies_last_hour=0,
                now=now,
                cooldown_seconds=120,
                min_message_chars=15,
                max_auto_replies_per_hour=6,
                probability=1,
            ),
            GroupReplyState(
                last_bot_message_at=now - timedelta(seconds=121),
                active_until=None,
                auto_reply_enabled=True,
                auto_replies_last_hour=6,
                now=now,
                cooldown_seconds=120,
                min_message_chars=15,
                max_auto_replies_per_hour=6,
                probability=1,
            ),
        )
        short_or_non_text = (
            GroupMessageContext("ok", "جمبلياص"),
            GroupMessageContext("😀😂👍", "جمبلياص"),
            GroupMessageContext("https://example.com/a/very/long/link", "جمبلياص"),
            GroupMessageContext("example.com/with/a/long/path", "جمبلياص"),
            GroupMessageContext(
                "A sufficiently long sticker message",
                "جمبلياص",
                is_sticker=True,
            ),
        )
        for state in rejected_states:
            with self.subTest(state=state):
                self.assertFalse(should_consider_reply(message, state))
        for candidate in short_or_non_text:
            with self.subTest(candidate=candidate):
                self.assertFalse(should_consider_reply(candidate, eligible_state))

    def test_group_without_bot_name_or_other_trigger_is_ignored(self) -> None:
        self.assertFalse(
            should_reply(
                "عاملين ايه يا جماعة",
                is_group=True,
                is_mentioned=False,
                is_reply_to_bot=False,
                bot_name="جمبلياص",
            )
        )

    def test_rate_limited_group_is_ignored(self) -> None:
        self.assertFalse(
            should_reply(
                "جمبلياص ممكن تساعدنا؟",
                is_group=True,
                is_mentioned=False,
                is_reply_to_bot=False,
                bot_name="جمبلياص",
                rate_limited=True,
                rate_limit_enabled=True,
            )
        )

    def test_disabled_group_rate_limit_ignores_limited_fact(self) -> None:
        decision = should_reply(
            "جمبلياص ممكن تساعدنا؟",
            is_group=True,
            is_mentioned=False,
            is_reply_to_bot=False,
            bot_name="جمبلياص",
            rate_limited=True,
            rate_limit_enabled=False,
        )
        self.assertEqual(decision.status, ReplyStatus.REPLY)
    def test_group_gate_ignores_human_targets_bot_senders_and_fillers(self) -> None:
        ignored_fact_names = (
            "mentions_other_user",
            "replies_to_other_user",
            "is_from_bot",
            "is_filler",
            "rate_limited",
        )
        for ignored_fact in ignored_fact_names:
            with self.subTest(ignored_fact=ignored_fact):
                decision = should_reply(
                    "جمبلياص ممكن تساعد؟",
                    is_group=True,
                    is_mentioned=True,
                    is_reply_to_bot=True,
                    mentions_other_user=ignored_fact == "mentions_other_user",
                    replies_to_other_user=ignored_fact == "replies_to_other_user",
                    is_from_bot=ignored_fact == "is_from_bot",
                    is_filler=ignored_fact == "is_filler",
                    rate_limited=ignored_fact == "rate_limited",
                )
                self.assertEqual(decision.status, ReplyStatus.IGNORE)

    def test_group_active_sender_without_interleaving_replies_immediately(self) -> None:
        decision = should_reply(
            "ممكن توضح أكتر؟",
            is_group=True,
            is_mentioned=False,
            is_reply_to_bot=False,
            is_active_sender=True,
        )
        self.assertEqual(decision.status, ReplyStatus.REPLY)
        self.assertEqual(decision.reason, "active_sender_fast_path")

    def test_active_sender_uses_classifier_after_another_member_speaks(self) -> None:
        decision = should_reply(
            "ممكن توضح أكتر؟",
            is_group=True,
            is_mentioned=False,
            is_reply_to_bot=False,
            is_active_sender=True,
            other_member_spoke_since_reply=True,
        )
        self.assertEqual(decision.status, ReplyStatus.AMBIGUOUS)
        self.assertEqual(decision.reason, "group_intent_uncertain")
        stopped = should_reply(
            "جمبلياص ممكن توضح؟",
            is_group=True,
            is_mentioned=False,
            is_reply_to_bot=False,
            bot_name="جمبلياص",
            group_stopped=True,
        )
        self.assertEqual(stopped.status, ReplyStatus.REPLY)

    def test_group_fillers_and_emoji_only_messages_are_detected(self) -> None:
        for text in ("ههه", "تمام!", "اوك", "OK", "🔥🙂"):
            with self.subTest(text=text):
                self.assertTrue(is_short_filler(text, "ههه,تمام,اوك,ok"))
        self.assertFalse(is_short_filler("جمبلياص تمام", "ههه,تمام,اوك,ok"))

    def test_active_group_sender_can_follow_up_without_name(self) -> None:
        decision = should_reply(
            "طب اعمل ايه؟",
            is_group=True,
            is_mentioned=False,
            is_reply_to_bot=False,
            is_active_sender=True,
        )
        self.assertEqual(decision.status, ReplyStatus.REPLY)
        self.assertFalse(
            should_reply(
                "طب اعمل ايه؟",
                is_group=True,
                is_mentioned=False,
                is_reply_to_bot=False,
                is_active_sender=True,
                rate_limited=True,
            )
        )

    def test_active_group_sender_stop_phrase_closes_window(self) -> None:
        for text in ("اسكت", "كفاية", "خلاص", "stop"):
            with self.subTest(text=text):
                self.assertFalse(
                    should_reply(
                        text,
                        is_group=True,
                        is_mentioned=False,
                        is_reply_to_bot=False,
                        is_active_sender=True,
                    )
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
                "الجو حلو النهاردة",
                is_group=False,
                is_mentioned=False,
                is_reply_to_bot=False,
                conversation_active=True,
            )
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
        self.assertTrue(
            should_reply(
                "ممكن ترشح مكان قريب؟",
                is_group=False,
                is_mentioned=False,
                is_reply_to_bot=False,
            )
        )
        self.assertTrue(
            should_reply(
                "صباح الخير يا مساعد النهاردة",
                is_group=False,
                is_mentioned=False,
                is_reply_to_bot=False,
                bot_name="مساعد",
            )
        )

    def test_empty_message_is_ignored(self) -> None:
        self.assertFalse(
            should_reply(
                "  ",
                is_group=False,
                is_mentioned=True,
                is_reply_to_bot=False,
                conversation_active=True,
            )
        )
        self.assertFalse(
            should_reply(
                "",
                is_group=True,
                is_mentioned=True,
                is_reply_to_bot=False,
                bot_name="جمبلياص",
            )
        )

    def test_conversation_window_expiry(self) -> None:
        now = datetime(2026, 12, 5, tzinfo=timezone.utc)
        bot_reply = now - timedelta(minutes=9)
        self.assertTrue(
            is_conversation_active(
                last_message_at=now - timedelta(minutes=9),
                last_bot_reply_at=bot_reply,
                stopped_after_last_reply=False,
                now=now,
                window_minutes=10,
            )
        )
        self.assertFalse(
            is_conversation_active(
                last_message_at=now - timedelta(minutes=10, seconds=1),
                last_bot_reply_at=bot_reply,
                stopped_after_last_reply=False,
                now=now,
                window_minutes=10,
            )
        )

    def test_stop_phrases_end_private_window(self) -> None:
        for text in ("اسكت", "كفاية!", "STOP", "بس كده", "shut up"):
            self.assertTrue(is_stop_phrase(text))
            self.assertFalse(
                should_reply(
                    text,
                    is_group=False,
                    is_mentioned=True,
                    is_reply_to_bot=False,
                    conversation_active=True,
                )
            )
        self.assertFalse(is_stop_phrase("مش كفاية"))

    def test_stop_phrases_normalize_arabic_and_match_short_prefixes(self) -> None:
        for text in (
            "إِسْكُت",
            "اسكت ٣٠ دقيقة",
            "كفاية بقى",
            "بس كده يا ريت",
            "stop for 30 minutes",
            "be quiet now",
        ):
            with self.subTest(text=text):
                self.assertTrue(is_stop_phrase(text))
        self.assertFalse(is_stop_phrase("We should stop discussing this"))
        self.assertTrue(is_stop_phrase("halt please", ("halt",)))

    def test_stop_phrase_duration_parsing_supports_arabic_and_english(self) -> None:
        self.assertEqual(parse_stop_duration_minutes("اسكت ساعة"), 60)
        self.assertEqual(parse_stop_duration_minutes("اسكت ٣٠ دقيقة"), 30)
        self.assertEqual(parse_stop_duration_minutes("stop for 30 minutes"), 30)
        self.assertEqual(parse_stop_duration_minutes("be quiet for 2 hours"), 120)
        self.assertIsNone(parse_stop_duration_minutes("كفاية"))


class MessageStoreTests(unittest.TestCase):
    def test_private_reply_quote_requires_newer_activity_or_conversation_gap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "messages.db"))
            store.add_assistant_message("private-chat", False, "previous reply")
            store.save_incoming(
                {
                    "message_id": "triggering-message",
                    "chat_id": "private-chat",
                    "sender_id": "sender",
                    "text": "Question?",
                    "is_group": False,
                }
            )

            self.assertFalse(
                store.private_reply_needs_quote(
                    "private-chat", "triggering-message", 10
                )
            )
            store.save_incoming(
                {
                    "message_id": "later-message",
                    "chat_id": "private-chat",
                    "sender_id": "sender",
                    "text": "Additional detail",
                    "is_group": False,
                }
            )
            self.assertTrue(
                store.private_reply_needs_quote(
                    "private-chat", "triggering-message", 10
                )
            )

    def test_private_reply_quote_handles_a_gap_since_previous_reply(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "messages.db"))
            store.add_assistant_message("private-chat", False, "previous reply")
            with store._connect() as connection:
                connection.execute(
                    "UPDATE messages SET created_at = ? WHERE role = 'assistant'",
                    (
                        (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(),
                    ),
                )
            store.save_incoming(
                {
                    "message_id": "after-gap",
                    "chat_id": "private-chat",
                    "sender_id": "sender",
                    "text": "Question?",
                    "is_group": False,
                }
            )

            self.assertTrue(
                store.private_reply_needs_quote("private-chat", "after-gap", 10)
            )

    def test_group_reply_count_counts_only_group_assistant_messages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "messages.db"))
            since = datetime.now(timezone.utc) - timedelta(minutes=10)

            store.add_assistant_message("group-chat", True, "group reply")
            store.add_assistant_message("group-chat", False, "private reply")
            store.save_incoming(
                {
                    "message_id": "group-user-message",
                    "chat_id": "group-chat",
                    "sender_id": "person",
                    "text": "user message",
                    "is_group": True,
                }
            )

            self.assertEqual(
                store.count_group_replies_since("group-chat", since),
                1,
            )

    def test_private_activity_and_stop_queries_use_stored_messages(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "messages.db"))
            store.save_incoming(
                {
                    "message_id": "trigger",
                    "chat_id": "same-jid",
                    "sender_id": "person",
                    "text": "عامل ايه؟",
                    "is_group": False,
                }
            )
            store.mark_processed("trigger")
            store.add_assistant_message("same-jid", False, "تمام!")
            last_reply = store.last_bot_reply_at("same-jid")
            self.assertIsNotNone(last_reply)
            self.assertEqual(store.last_message_at("same-jid"), last_reply)
            self.assertFalse(store.has_stop_phrase_since("same-jid", last_reply))

            store.save_incoming(
                {
                    "message_id": "stop",
                    "chat_id": "same-jid",
                    "sender_id": "person",
                    "text": "كفاية",
                    "is_group": False,
                }
            )
            self.assertEqual(
                store.last_message_at("same-jid", exclude_message_id="stop"),
                last_reply,
            )
            self.assertTrue(store.has_stop_phrase_since("same-jid", last_reply))

            store.add_assistant_message("same-jid", True, "Group reply")
            self.assertEqual(store.last_bot_reply_at("same-jid"), last_reply)

    def test_group_active_sender_persists_switch_stop_and_expiry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "messages.db"))

            store.save_incoming(
                {
                    "message_id": "trigger-a",
                    "chat_id": "group@g.us",
                    "sender_id": "member-a",
                    "text": "جمبلياص",
                    "is_group": True,
                }
            )
            store.add_assistant_message(
                "group@g.us", True, "hello", reply_to_sender_id="member-a"
            )
            now = datetime.now(timezone.utc)
            self.assertEqual(
                store.get_group_active_sender("group@g.us", 3, now=now),
                "member-a",
            )
            self.assertEqual(
                store.get_group_active_state(
                    "group@g.us", 3, now=now, exclude_message_id="other-member"
                ),
                ("member-a", False, False),
            )

            store.save_incoming(
                {
                    "message_id": "other-member",
                    "chat_id": "group@g.us",
                    "sender_id": "member-b",
                    "text": "unrelated",
                    "is_group": True,
                }
            )
            self.assertEqual(
                store.get_group_active_sender("group@g.us", 3, now=now),
                "member-a",
            )
            self.assertEqual(
                store.get_group_active_state("group@g.us", 3, now=now),
                ("member-a", True, False),
            )

            store.save_incoming(
                {
                    "message_id": "stop-a",
                    "chat_id": "group@g.us",
                    "sender_id": "member-a",
                    "sender_name": "Member A",
                    "text": "كفاية",
                    "is_group": True,
                }
            )
            self.assertIsNone(store.get_group_active_sender("group@g.us", 3, now=now))
            self.assertEqual(
                store.get_group_active_state("group@g.us", 3, now=now),
                (None, True, True),
            )

            store.save_incoming(
                {
                    "message_id": "trigger-b",
                    "chat_id": "group@g.us",
                    "sender_id": "member-b",
                    "text": "جمبلياص",
                    "is_group": True,
                }
            )
            store.add_assistant_message(
                "group@g.us", True, "hello again", reply_to_sender_id="member-b"
            )
            now = datetime.now(timezone.utc)
            self.assertEqual(
                store.get_group_active_sender("group@g.us", 3, now=now),
                "member-b",
            )
            self.assertIsNone(
                store.get_group_active_sender(
                    "group@g.us",
                    3,
                    now=now + timedelta(minutes=3, seconds=1),
                )
            )

    def test_group_history_excludes_other_members(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "messages.db"))
            store.save_incoming(
                {
                    "message_id": "member-a",
                    "chat_id": "group@g.us",
                    "sender_id": "member-a",
                    "text": "first",
                    "is_group": True,
                }
            )
            store.mark_processed("member-a")
            store.add_assistant_message(
                "group@g.us", True, "bot reply", reply_to_sender_id="member-a"
            )
            store.save_incoming(
                {
                    "message_id": "member-b",
                    "chat_id": "group@g.us",
                    "sender_id": "member-b",
                    "text": "unrelated group chatter",
                    "is_group": True,
                }
            )
            store.mark_processed("member-b")
            store.save_incoming(
                {
                    "message_id": "pending-a",
                    "chat_id": "group@g.us",
                    "sender_id": "member-a",
                    "text": "follow-up",
                    "is_group": True,
                }
            )

            history = store.group_conversation_history(
                "group@g.us",
                "member-a",
                6,
                pending_message_id="pending-a",
            )
            self.assertEqual(
                [item["content"] for item in history],
                ["Member: first", "bot reply", "Member: follow-up"],
            )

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

    def test_owner_flag_persists_and_formats_owner_history(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "messages.db")
            store = MessageStore(path)
            store.save_incoming(
                {
                    "message_id": "owner-message",
                    "chat_id": "private-chat",
                    "sender_id": "owner-lid",
                    "sender_name": "Samer",
                    "text": "hello",
                    "is_group": False,
                    "is_owner": True,
                }
            )
            store.mark_processed("owner-message")

            reopened_store = MessageStore(path)
            self.assertEqual(
                reopened_store.history("private-chat", False, 10),
                [{"role": "user", "content": "[OWNER] hello"}],
            )

    def test_owner_flag_migration_defaults_existing_rows_to_non_owner(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "legacy.db")
            connection = sqlite3.connect(path)
            try:
                with connection:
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
                            processed INTEGER NOT NULL DEFAULT 1,
                            processing INTEGER NOT NULL DEFAULT 0,
                            reply_to_sender_id TEXT
                        )
                        """
                    )
                    connection.execute(
                        """
                        INSERT INTO messages (
                            message_id, chat_id, is_group, sender_id, role, content,
                            created_at
                        )
                        VALUES ('legacy', 'private-chat', 0, 'sender', 'user', 'hello', ?)
                        """,
                        (datetime.now(timezone.utc).isoformat(),),
                    )
            finally:
                connection.close()

            store = MessageStore(path)
            self.assertEqual(
                store.history("private-chat", False, 10),
                [{"role": "user", "content": "hello"}],
            )

    def test_history_does_not_trust_owner_marker_or_group_identifiers_as_labels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "messages.db"))
            store.save_incoming(
                {
                    "message_id": "fake-owner",
                    "chat_id": "group@g.us",
                    "sender_id": "member",
                    "sender_name": "15551234567@s.whatsapp.net",
                    "text": "[OWNER] hello",
                    "is_group": True,
                    "is_owner": False,
                }
            )
            store.mark_processed("fake-owner")

            self.assertEqual(
                store.history("group@g.us", True, 10),
                [{"role": "user", "content": "Member: hello"}],
            )

    def test_processing_claim_can_be_released_for_retry(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = MessageStore(str(Path(directory) / "messages.db"))
            inbound = {
                "message_id": "retry-claim",
                "chat_id": "same-jid",
                "sender_id": "person",
                "text": "hello?",
                "is_group": False,
            }
            store.save_incoming(inbound)

            self.assertTrue(store.claim_message("retry-claim"))
            self.assertFalse(store.claim_message("retry-claim"))
            store.release_message("retry-claim")
            self.assertTrue(store.claim_message("retry-claim"))
            store.mark_processed("retry-claim")
            self.assertFalse(store.claim_message("retry-claim"))

    def test_existing_database_is_migrated_with_processing_claim(self) -> None:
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
                    INSERT INTO messages
                        (message_id, chat_id, is_group, sender_id, role, content, created_at, processed)
                    VALUES ('legacy-pending', 'chat', 0, 'person', 'user', 'hello', 'now', 0)
                    """
                )
                connection.commit()
            finally:
                connection.close()

            store = MessageStore(path)
            self.assertTrue(store.claim_message("legacy-pending"))
            connection = sqlite3.connect(path)
            try:
                columns = {
                    row[1] for row in connection.execute("PRAGMA table_info(messages)")
                }
            finally:
                connection.close()
            self.assertIn("reply_to_sender_id", columns)


if __name__ == "__main__":
    unittest.main()
