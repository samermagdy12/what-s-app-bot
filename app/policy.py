from dataclasses import dataclass
from enum import Enum
import random
import re
import unicodedata
from datetime import datetime, timedelta

_ARABIC_QUESTION = re.compile(r"[؟?]")
_URL = re.compile(
    r"(?:https?://|www\.)\S+"
    r"|(?<![\w@])(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}(?:/\S*)?",
    re.IGNORECASE,
)
_DIRECT_REQUEST = re.compile(
    r"\b(?:ممكن|عايز|عاوز|قول|اشرح|ساعدني|رد|ترجم|احكي|اقترح)\b",
    re.IGNORECASE,
)
STOP_PHRASES = (
    "اسكت",
    "اسكتي",
    "كفاية",
    "بس كده",
    "خلاص",
    "بس",
    "stop",
    "shut up",
    "be quiet",
)
_STOP_PREFIX_MAX_WORDS = 6
_ARABIC_DIGITS = str.maketrans(
    {
        chr(base + digit): str(digit)
        for base in (0x0660, 0x06F0)
        for digit in range(10)
    }
)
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


@dataclass(frozen=True)
class GroupMessageContext:
    text: str
    bot_name: str
    is_mentioned: bool = False
    is_reply_to_bot: bool = False
    is_owner: bool = False
    is_sticker: bool = False
    mentions_other_user: bool = False
    replies_to_other_user: bool = False
    is_filler: bool = False


@dataclass(frozen=True)
class GroupReplyState:
    last_bot_message_at: datetime | None
    active_until: datetime | None
    auto_reply_enabled: bool
    auto_replies_last_hour: int
    now: datetime
    cooldown_seconds: int
    min_message_chars: int
    max_auto_replies_per_hour: int
    probability: float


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


def has_explicit_group_signal(message: GroupMessageContext) -> bool:
    return bool(
        message.is_mentioned
        or message.is_reply_to_bot
        or message.is_owner
        or is_bot_name_mentioned(message.text, message.bot_name)
    )


def should_consider_reply(
    message: GroupMessageContext,
    group_state: GroupReplyState,
) -> bool:
    if has_explicit_group_signal(message):
        return True

    if (
        group_state.active_until is not None
        and group_state.now <= group_state.active_until
    ):
        return True

    if (
        not group_state.auto_reply_enabled
        or message.is_sticker
        or message.mentions_other_user
        or message.replies_to_other_user
        or message.is_filler
        or is_stop_phrase(message.text)
        or len(message.text.strip()) < group_state.min_message_chars
    ):
        return False

    text_without_urls = _URL.sub("", message.text).strip()
    if not any(character.isalnum() for character in text_without_urls):
        return False

    if group_state.last_bot_message_at is not None:
        elapsed = group_state.now - group_state.last_bot_message_at
        if elapsed < timedelta(seconds=group_state.cooldown_seconds):
            return False

    if (
        group_state.auto_replies_last_hour
        >= group_state.max_auto_replies_per_hour
    ):
        return False

    return random.random() < group_state.probability


def _normalized_stop_text(text: str) -> str:
    normalized = normalize_arabic(text).casefold().translate(_ARABIC_DIGITS)
    return re.sub(r"[\W_]+", " ", normalized).strip()


def _stop_phrase_match(
    text: str,
    phrases: tuple[str, ...] = STOP_PHRASES,
) -> tuple[str, str] | None:
    normalized = _normalized_stop_text(text)
    words = normalized.split()
    for phrase in sorted(phrases, key=lambda value: len(value.split()), reverse=True):
        normalized_phrase = _normalized_stop_text(phrase)
        if normalized == normalized_phrase:
            return normalized_phrase, ""
        if (
            normalized.startswith(f"{normalized_phrase} ")
            and len(words) <= _STOP_PREFIX_MAX_WORDS
        ):
            return normalized_phrase, normalized[len(normalized_phrase) :].strip()
    return None


def is_stop_phrase(text: str, phrases: tuple[str, ...] = STOP_PHRASES) -> bool:
    return _stop_phrase_match(text, phrases) is not None


def parse_stop_duration_minutes(
    text: str,
    phrases: tuple[str, ...] = STOP_PHRASES,
) -> int | None:
    match = _stop_phrase_match(text, phrases)
    if match is None:
        return None

    remainder = match[1]
    if not remainder:
        return None
    words = remainder.split()
    if words and words[0] in {"for", "لمده"}:
        words = words[1:]
    if not words:
        return None

    if len(words) == 1 and words[0] in {"hour", "hours", "hr", "hrs", "ساعه", "ساعات"}:
        return 60

    if len(words) != 2 or not words[0].isdigit():
        return None
    amount = int(words[0])
    unit = words[1]
    if amount <= 0:
        return None
    if unit in {"minute", "minutes", "min", "mins", "دقيقه", "دقايق", "دقائق"}:
        return amount
    if unit in {"hour", "hours", "hr", "hrs", "ساعه", "ساعات"}:
        return amount * 60
    return None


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
