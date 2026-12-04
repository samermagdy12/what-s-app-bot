import re

_ARABIC_QUESTION = re.compile(r"[؟?]")
_DIRECT_REQUEST = re.compile(
    r"\b(?:ممكن|عايز|عاوز|قول|اشرح|ساعدني|رد|ترجم|احكي|اقترح)\b",
    re.IGNORECASE,
)


def should_reply(
    text: str,
    *,
    is_group: bool,
    is_mentioned: bool,
    is_reply_to_bot: bool,
    bot_name: str = "بوت",
) -> bool:
    if not text.strip():
        return False
    if is_group:
        return is_mentioned or is_reply_to_bot
    return bool(
        is_mentioned
        or is_reply_to_bot
        or _ARABIC_QUESTION.search(text)
        or re.search(
            rf"^\s*(?:يا\s+)?{re.escape(bot_name)}\b", text, re.IGNORECASE
        )
        or re.search(r"^\s*(?:يا\s+)?(?:شات\s*جي\s*بي\s*تي|chatgpt)\b", text, re.IGNORECASE)
        or _DIRECT_REQUEST.search(text)
    )
