import re
import unicodedata
from collections.abc import Iterable


_BRACKET_CHARACTERS = "[](){}<>"
_RESERVED_NAME_MARKERS = ("owner", "silent", "skip")
_PHONE_JID_DOMAINS = {"s.whatsapp.net", "c.us"}


def sanitize_contact_name(name: str) -> str:
    cleaned = "".join(
        " " if character in "\r\n" else character
        for character in name
        if character in "\r\n"
        or (
            character not in _BRACKET_CHARACTERS
            and not unicodedata.category(character).startswith("C")
        )
    )
    cleaned = cleaned[:30].strip()
    if not cleaned:
        raise ValueError("Contact name cannot be empty")
    if any(marker in cleaned.casefold() for marker in _RESERVED_NAME_MARKERS):
        raise ValueError("Contact name contains a reserved marker")
    return cleaned


def normalize_phone_number(value: str) -> str | None:
    if any(
        not character.isdecimal() and character not in "+(). -"
        for character in value
    ):
        return None
    digits = "".join(
        str(unicodedata.digit(character))
        for character in value
        if character.isdecimal()
    )
    return digits if 7 <= len(digits) <= 15 else None


def normalize_contact_identity(identifier: str) -> tuple[str, str] | None:
    value = re.sub(r":\d+@", "@", identifier.strip()).casefold()
    local_part, separator, domain = value.rpartition("@")
    if not separator:
        return None
    digits = "".join(
        str(unicodedata.digit(character))
        for character in local_part
        if character.isdecimal()
    )
    if not digits:
        return None
    if domain in _PHONE_JID_DOMAINS:
        return "jid", f"{digits}@s.whatsapp.net"
    if domain == "lid":
        return "lid", f"{digits}@lid"
    return None


def normalize_contact_username(username: str | None) -> str | None:
    if not username:
        return None
    normalized = "".join(
        character
        for character in username
        if not unicodedata.category(character).startswith("C")
    ).strip().casefold()
    return normalized[:128] or None


def split_contact_identities(
    identifiers: Iterable[str],
) -> tuple[str | None, str | None]:
    jid: str | None = None
    lid: str | None = None
    for identifier in identifiers:
        identity = normalize_contact_identity(identifier)
        if identity is None:
            continue
        kind, value = identity
        if kind == "jid" and jid is None:
            jid = value
        elif kind == "lid" and lid is None:
            lid = value
    return jid, lid
