from dataclasses import dataclass
from enum import Enum
import re
import unicodedata
from datetime import datetime, timedelta

_ARABIC_QUESTION = re.compile(r"[؟?]")
_DIRECT_REQUEST = re.compile(
    r"\b(?:ممكن|عايز|عاوز|قول|اشرح|ساعدني|رد|ترجم|احكي|اقترح)\b",
    re.IGNORECASE,
)
_STOP_PHRASES = {"اسكت", "كفاية", "خلاص", "stop"}
_ARABIC_NORMALIZATION = str.maketrans(
    {
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ى": "ي",
        "ة": "ه",
    }
)


class ReplyStatus(str, Enum):
    REPLY = "REPLY"
    IGNORE = "IGNORE"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass(frozen=True)
class ReplyDecision:
    status: ReplyStatus
    reason: str

    def __bool__(self) -> bool:
        return self.status is ReplyStatus.REPLY


def normalize_arabic(text: str) -> str:
    without_diacritics = "".join(
        character
        for character in text
        if character != "ـ" and unicodedata.category(character) != "Mn"
    )
    return without_diacritics.translate(_ARABIC_NORMALIZATION)


def is_bot_name_mentioned(text: str, bot_name: str) -> bool:
    normalized_name = normalize_arabic(bot_name).strip()
    if not normalized_name:
        return False
    pattern = rf"(?<!\w)(?:يا\s+)?{re.escape(normalized_name)}(?!\w)"
    return re.search(pattern, normalize_arabic(text), re.IGNORECASE) is not None


def is_stop_phrase(text: str) -> bool:
    normalized = re.sub(r"[\W_]+", " ", text.casefold()).strip()
    return normalized in _STOP_PHRASES


def is_short_filler(text: str, configured_fillers: str) -> bool:
    def normalize_filler(value: str) -> str:
        normalized = normalize_arabic(value).casefold()
        return re.sub(r"[^\w]+", "", normalized)

    normalized_text = normalize_filler(text)
    if normalized_text and normalized_text in {
        normalize_filler(item)
        for item in configured_fillers.split(",")
        if item.strip()
    }:
        return True

    visible_characters = [
        character
        for character in text
        if not character.isspace()
        and character not in {"\u200d", "\ufe0e", "\ufe0f"}
        and not 0xE0020 <= ord(character) <= 0xE007F
    ]
    if not visible_characters:
        return False
    has_emoji = False
    keycap = "\u20e3" in text
    for character in visible_characters:
        codepoint = ord(character)
        category = unicodedata.category(character)
        if (
            category in {"So", "Sk", "Me"}
            or 0x1F1E6 <= codepoint <= 0x1F1FF
            or (keycap and character.isdigit())
        ):
            has_emoji = True
            continue
        return False
    return has_emoji


def is_conversation_active(
    *,
    last_message_at: datetime | None,
    last_bot_reply_at: datetime | None,
    stopped_after_last_reply: bool,
    now: datetime,
    window_minutes: int,
) -> bool:
    if (
        last_message_at is None
        or last_bot_reply_at is None
        or stopped_after_last_reply
    ):
        return False
    elapsed = now - last_message_at
    return timedelta(0) <= elapsed <= timedelta(minutes=window_minutes)


def should_quote_reply(
    *,
    is_group: bool,
    quote_mode: str,
    private_conversation_needs_quote: bool = False,
) -> bool:
    if quote_mode == "off":
        return False
    if is_group:
        return quote_mode in {"groups", "all"}
    return quote_mode == "all" and private_conversation_needs_quote


def should_reply(
    text: str,
    *,
    is_group: bool,
    is_mentioned: bool,
    is_reply_to_bot: bool,
    bot_name: str = "بوت",
    conversation_active: bool = False,
    rate_limited: bool = False,
    rate_limit_enabled: bool = True,
    is_active_sender: bool = False,
    other_member_spoke_since_reply: bool = False,
    group_stopped: bool = False,
    mentions_other_user: bool = False,
    replies_to_other_user: bool = False,
    is_from_bot: bool = False,
    is_filler: bool = False,
) -> ReplyDecision:
    if not text.strip():
        return ReplyDecision(ReplyStatus.IGNORE, "empty_text")
    if is_from_bot:
        return ReplyDecision(ReplyStatus.IGNORE, "bot_sender")
    name_mentioned = is_bot_name_mentioned(text, bot_name)
    if is_group:
        if rate_limit_enabled and rate_limited:
            return ReplyDecision(ReplyStatus.IGNORE, "group_rate_limited")
        if mentions_other_user:
            return ReplyDecision(ReplyStatus.IGNORE, "mentions_other_user")
        if replies_to_other_user:
            return ReplyDecision(ReplyStatus.IGNORE, "replies_to_other_user")
        if is_filler:
            return ReplyDecision(ReplyStatus.IGNORE, "short_filler")
        if is_stop_phrase(text):
            return ReplyDecision(ReplyStatus.IGNORE, "stop_phrase")
        if is_mentioned or is_reply_to_bot or name_mentioned:
            return ReplyDecision(ReplyStatus.REPLY, "explicit_bot_signal")
        if group_stopped:
            return ReplyDecision(ReplyStatus.IGNORE, "group_stopped")
        if is_active_sender and not other_member_spoke_since_reply:
            return ReplyDecision(ReplyStatus.REPLY, "active_sender_fast_path")
        return ReplyDecision(ReplyStatus.AMBIGUOUS, "group_intent_uncertain")
    if is_stop_phrase(text):
        return ReplyDecision(ReplyStatus.IGNORE, "stop_phrase")
    if conversation_active:
        return ReplyDecision(ReplyStatus.REPLY, "private_conversation_active")
    should_reply_privately = bool(
        is_mentioned
        or is_reply_to_bot
        or _ARABIC_QUESTION.search(text)
        or name_mentioned
        or re.search(r"^\s*(?:يا\s+)?(?:شات\s*جي\s*بي\s*تي|chatgpt)\b", text, re.IGNORECASE)
        or _DIRECT_REQUEST.search(text)
    )
    if should_reply_privately:
        return ReplyDecision(ReplyStatus.REPLY, "private_trigger")
    return ReplyDecision(ReplyStatus.IGNORE, "no_private_trigger")
