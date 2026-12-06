from dataclasses import dataclass
import re


HELP_TEXT = """Available commands (owner only, except /help):

/help - Show this list.
/model - Show the model currently in use.
/model <name> - Switch to another Gemini model (validated against the available models list).
/models - List the available Flash models.
/usage [today|week|all] - Show Gemini call counts and token usage by kind, model and chat.
/status - Show the current model, uptime, active settings and paused state.
/autoreply on|off - Enable or disable unsolicited replies in this group.
/intent on|off - Enable or disable unsolicited replies globally.
/memory - Show this chat's saved facts and summary length.
/forget [fact number] - Clear this chat's memory or remove one fact.
/remember <text> - Save a fact for this chat.
/name <name> - Name the sender of the replied-to message.
/name <phone_number> <name> - Save a contact by phone number.
/contacts - List saved contacts with masked numbers.
/forget <name> - Remove a saved contact.
/mute [minutes] - Mute this chat.
/unmute - Unmute this chat.
/muted - List muted chats.
/pause - Stop all bot replies (owner commands keep working).
/resume - Resume bot replies."""
NOT_OWNER_TEXT = "Only the owner can use this command."
UNKNOWN_COMMAND_TEXT = "Unknown command. Send /help for the list."
KNOWN_COMMANDS = frozenset(
    {
        "help",
        "model",
        "models",
        "usage",
        "status",
        "autoreply",
        "intent",
        "memory",
        "name",
        "contacts",
        "forget",
        "remember",
        "mute",
        "unmute",
        "muted",
        "pause",
        "resume",
        "whoami",
    }
)
NOT_OWNER_REPLY_INTERVAL_SECONDS = 60.0


@dataclass(frozen=True)
class ParsedCommand:
    name: str
    arguments: tuple[str, ...]


def parse_command(text: str) -> ParsedCommand | None:
    stripped = text.strip()
    if not stripped.startswith("/"):
        return None
    parts = stripped[1:].split()
    if not parts:
        return ParsedCommand("", ())
    return ParsedCommand(parts[0].casefold(), tuple(parts[1:]))


class NotOwnerReplyThrottle:
    def __init__(self) -> None:
        self._last_reply_at: dict[str, float] = {}

    def allow(self, sender_ids: list[str], now: float) -> bool:
        identities = {
            re.sub(r":\d+@", "@", identifier.strip()).casefold()
            for identifier in sender_ids
            if identifier.strip()
        }
        if not identities:
            return False

        self._last_reply_at = {
            identity: replied_at
            for identity, replied_at in self._last_reply_at.items()
            if now - replied_at < NOT_OWNER_REPLY_INTERVAL_SECONDS
        }
        if any(
            now - self._last_reply_at.get(identity, float("-inf"))
            < NOT_OWNER_REPLY_INTERVAL_SECONDS
            for identity in identities
        ):
            return False

        for identity in identities:
            self._last_reply_at[identity] = now
        return True


# def _phone_digits(identifier: str) -> str:
#     value = identifier.strip()
#     if "@" in value:
#         local_part, domain = value.rsplit("@", 1)
#         if domain.casefold() not in {"s.whatsapp.net", "c.us"}:
#             return ""
#     else:
#         local_part = value
#     local_part = local_part.split(":", 1)[0]
#     return re.sub(r"\D", "", local_part)


def _normalize_identity(identifier: str) -> tuple[str, str] | None:
    value = identifier.strip()
    if "@" in value:
        local_part, domain = value.rsplit("@", 1)
        domain = domain.casefold()
    else:
        local_part, domain = value, "s.whatsapp.net"
    local_part = local_part.split(":", 1)[0]
    digits = re.sub(r"\D", "", local_part)
    if not digits:
        return None
    if domain in {"s.whatsapp.net", "c.us"}:
        return ("phone", digits)
    if domain == "lid":
        return ("lid", digits)
    return None


def is_owner(sender_ids: list[str], configured_numbers: str) -> bool:
    owners = {
        identity
        for item in configured_numbers.split(",")
        if (identity := _normalize_identity(item))
    }
    senders = {
        identity
        for item in sender_ids
        if (identity := _normalize_identity(item))
    }
    return bool(owners & senders)


def whoami_response(sender_ids: list[str]) -> str:
    phone_jid = ""
    lid_jid = ""
    for identifier in sender_ids:
        value = re.sub(r":\d+@", "@", identifier.strip())
        local_part, separator, domain = value.rpartition("@")
        if not separator:
            continue
        if domain.casefold() in {"s.whatsapp.net", "c.us"} and local_part.isdigit():
            phone_jid = phone_jid or value
        elif domain.casefold() == "lid" and local_part.isdigit():
            lid_jid = lid_jid or value
    return f"Phone JID: {phone_jid or 'not available'}\nLID JID: {lid_jid or 'not available'}"
