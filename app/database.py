import hashlib
import re
import sqlite3
import unicodedata
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, TypedDict
from uuid import uuid4

from app.contacts import (
    normalize_contact_username,
    sanitize_contact_name,
    split_contact_identities,
)
from app.policy import is_stop_phrase


class UsageTotals(TypedDict):
    calls: int
    prompt_tokens: int
    completion_tokens: int
    thinking_tokens: int


class UsageByKind(UsageTotals):
    kind: str


class UsageByModel(UsageTotals):
    model: str


class TopChatUsage(TypedDict):
    chat_ref: str
    total_tokens: int


class UsageSummary(TypedDict):
    total: UsageTotals
    by_kind: list[UsageByKind]
    by_model: list[UsageByModel]
    top_chats: list[TopChatUsage]


def _usage_totals(row: sqlite3.Row) -> UsageTotals:
    return {
        "calls": int(row["calls"]),
        "prompt_tokens": int(row["prompt_tokens"]),
        "completion_tokens": int(row["completion_tokens"]),
        "thinking_tokens": int(row["thinking_tokens"]),
    }


def _strip_owner_marker(text: str) -> str:
    return re.sub(r"\[\s*OWNER\s*\]", "", text, flags=re.IGNORECASE).strip()


def _safe_group_label(label: str) -> str:
    value = label.strip()
    digits = re.sub(r"\D", "", value)
    if (
        not value
        or "@" in value
        or (
            len(digits) >= 7
            and re.fullmatch(r"[\d+\s().-]+", value) is not None
        )
    ):
        return "Member"
    return value[:40]


def _safe_chat_label(label: str, is_group: bool) -> str:
    if is_group:
        return "Group chat"
    value = label.strip()
    digits = re.sub(r"\D", "", value)
    if (
        not value
        or "@" in value
        or not re.search(r"[A-Za-z]", value)
        or len(digits) >= 7
    ):
        return "Private chat"
    return value[:64]


def _quoted_reply_prefix(row: sqlite3.Row) -> str | None:
    media_type = row["quoted_media_type"]
    if not media_type:
        return None

    if bool(row["quoted_is_bot"]):
        sender_name = "Gumbliyas"
    elif bool(row["quoted_is_owner"]):
        sender_name = "OWNER"
    else:
        sender_name = str(row["quoted_contact_name"] or "unknown")

    quoted_text = row["quoted_text"]
    if quoted_text is not None:
        safe_text = "".join(
            character
            for character in str(quoted_text)
            if not unicodedata.category(character).startswith("C")
        )[:1000].replace('"', '\\"')
        if safe_text.strip():
            return f'[Replying to {sender_name}: "{safe_text}"]'

    allowed_media_types = {
        "text",
        "image",
        "video",
        "audio",
        "sticker",
        "document",
        "other",
    }
    if media_type not in allowed_media_types:
        media_type = "other"
    return (
        f"[Replying to {sender_name}: "
        f"a {media_type} message with no text]"
    )


def _history_content(row: sqlite3.Row, is_group: bool) -> str:
    content = _strip_owner_marker(str(row["content"]))
    group_body: str | None = None
    group_label: str | None = None
    if is_group and ": " in content:
        label, separator, body = content.partition(": ")
        group_label = _safe_group_label(label)
        if group_label == "Member":
            content = f"Member{separator}{body}"
        group_body = body
    quoted_prefix = _quoted_reply_prefix(row)
    if quoted_prefix is not None:
        is_owner = bool(row["is_owner"])
        contact_name = str(row["contact_name"] or "").strip()
        if is_group and group_label is not None and group_body is not None:
            if is_owner:
                speaker_label = "[OWNER]"
            elif contact_name:
                speaker_label = f"[{contact_name}]"
            else:
                speaker_label = f"{group_label}:"
            return f"{speaker_label} {quoted_prefix}\n{group_body}".strip()
        speaker_label = (
            "[OWNER]"
            if is_owner
            else f"[{contact_name}]" if contact_name else ""
        )
        content = f"{speaker_label} {quoted_prefix}\n{content}".strip()
        return content
    if bool(row["is_owner"]):
        return f"[OWNER] {content}".strip()
    contact_name = str(row["contact_name"] or "").strip()
    if contact_name:
        if is_group and group_body is not None:
            content = group_body
        return f"[{contact_name}] {content}".strip()
    return content


class MessageStore:
    def __init__(self, path: str) -> None:
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=10)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 10000")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    message_id TEXT NOT NULL UNIQUE,
                    chat_id TEXT NOT NULL,
                    is_group INTEGER NOT NULL CHECK (is_group IN (0, 1)),
                    sender_id TEXT NOT NULL,
                    sender_jid TEXT,
                    sender_lid TEXT,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    processed INTEGER NOT NULL DEFAULT 1 CHECK (processed IN (0, 1)),
                    processing INTEGER NOT NULL DEFAULT 0 CHECK (processing IN (0, 1)),
                    is_owner INTEGER NOT NULL DEFAULT 0 CHECK (is_owner IN (0, 1)),
                    quoted_stanza_id TEXT,
                    quoted_sender_jid TEXT,
                    quoted_sender_lid TEXT,
                    quoted_username TEXT,
                    quoted_text TEXT,
                    quoted_media_type TEXT,
                    quoted_is_bot INTEGER NOT NULL DEFAULT 0
                        CHECK (quoted_is_bot IN (0, 1)),
                    quoted_is_owner INTEGER NOT NULL DEFAULT 0
                        CHECK (quoted_is_owner IN (0, 1))
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(messages)").fetchall()
            }
            identity_columns_missing = (
                "sender_jid" not in columns or "sender_lid" not in columns
            )
            if "processing" not in columns:
                connection.execute(
                    "ALTER TABLE messages ADD COLUMN processing INTEGER NOT NULL DEFAULT 0 "
                    "CHECK (processing IN (0, 1))"
                )
            if "reply_to_sender_id" not in columns:
                connection.execute(
                    "ALTER TABLE messages ADD COLUMN reply_to_sender_id TEXT"
                )
            if "is_owner" not in columns:
                connection.execute(
                    "ALTER TABLE messages ADD COLUMN is_owner INTEGER NOT NULL DEFAULT 0 "
                    "CHECK (is_owner IN (0, 1))"
                )
            if "sender_jid" not in columns:
                connection.execute("ALTER TABLE messages ADD COLUMN sender_jid TEXT")
            if "sender_lid" not in columns:
                connection.execute("ALTER TABLE messages ADD COLUMN sender_lid TEXT")
            quoted_columns = {
                "quoted_stanza_id": "TEXT",
                "quoted_sender_jid": "TEXT",
                "quoted_sender_lid": "TEXT",
                "quoted_username": "TEXT",
                "quoted_text": "TEXT",
                "quoted_media_type": "TEXT",
                "quoted_is_bot": (
                    "INTEGER NOT NULL DEFAULT 0 CHECK (quoted_is_bot IN (0, 1))"
                ),
                "quoted_is_owner": (
                    "INTEGER NOT NULL DEFAULT 0 CHECK (quoted_is_owner IN (0, 1))"
                ),
            }
            for column, definition in quoted_columns.items():
                if column not in columns:
                    connection.execute(
                        f"ALTER TABLE messages ADD COLUMN {column} {definition}"
                    )
            if identity_columns_missing:
                legacy_rows = connection.execute(
                    """
                    SELECT id, sender_id, sender_jid, sender_lid FROM messages
                    WHERE sender_jid IS NULL OR sender_lid IS NULL
                    """
                ).fetchall()
                for row in legacy_rows:
                    sender_jid, sender_lid = split_contact_identities(
                        [str(row["sender_id"])]
                    )
                    if sender_jid is not None or sender_lid is not None:
                        connection.execute(
                            """
                            UPDATE messages
                            SET sender_jid = COALESCE(sender_jid, ?),
                                sender_lid = COALESCE(sender_lid, ?)
                            WHERE id = ?
                            """,
                            (sender_jid, sender_lid, row["id"]),
                        )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_chat "
                "ON messages(chat_id, is_group, id)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_state (
                    chat_id TEXT PRIMARY KEY,
                    is_group INTEGER NOT NULL CHECK (is_group IN (0, 1)),
                    chat_label TEXT NOT NULL,
                    muted_until TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS group_reply_state (
                    chat_id TEXT PRIMARY KEY,
                    auto_reply_enabled INTEGER NOT NULL DEFAULT 1
                        CHECK (auto_reply_enabled IN (0, 1)),
                    last_bot_message_at TEXT,
                    active_until TEXT
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS group_auto_reply_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    sent_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_group_auto_reply_events_chat_time "
                "ON group_auto_reply_events(chat_id, sent_at)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    thinking_tokens INTEGER NOT NULL DEFAULT 0,
                    chat_ref TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_usage_timestamp ON usage(timestamp)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_summaries (
                    chat_id TEXT PRIMARY KEY,
                    summary TEXT NOT NULL,
                    last_message_id TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS chat_facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    chat_id TEXT NOT NULL,
                    fact TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(chat_id, fact)
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_chat_facts_chat "
                "ON chat_facts(chat_id, id)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS contacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    jid TEXT,
                    lid TEXT,
                    username TEXT,
                    name TEXT NOT NULL,
                    added_at TIMESTAMP NOT NULL
                )
                """
            )
            contact_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(contacts)").fetchall()
            }
            if "username" not in contact_columns:
                connection.execute("ALTER TABLE contacts ADD COLUMN username TEXT")
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_contacts_jid "
                "ON contacts(jid) WHERE jid IS NOT NULL"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_contacts_lid "
                "ON contacts(lid) WHERE lid IS NOT NULL"
            )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_contacts_username "
                "ON contacts(username) WHERE username IS NOT NULL"
            )

    @staticmethod
    def hash_chat_ref(chat_id: str) -> str:
        return hashlib.sha256(chat_id.encode("utf-8")).hexdigest()[:16]

    def get_setting(self, key: str) -> str | None:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT value FROM settings WHERE key = ?",
                (key,),
            ).fetchone()
        return str(row["value"]) if row else None

    def set_setting(self, key: str, value: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO settings (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (key, value, datetime.now(timezone.utc).isoformat()),
            )

    def set_chat_mute(
        self,
        chat_id: str,
        is_group: bool,
        chat_label: str,
        muted_until: datetime | None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        expiry = muted_until.astimezone(timezone.utc).isoformat() if muted_until else None
        safe_label = _safe_chat_label(chat_label, is_group)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO chat_state (
                    chat_id, is_group, chat_label, muted_until, updated_at
                )
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    is_group = excluded.is_group,
                    chat_label = excluded.chat_label,
                    muted_until = excluded.muted_until,
                    updated_at = excluded.updated_at
                """,
                (chat_id, int(is_group), safe_label, expiry, now),
            )

    def is_chat_muted(
        self,
        chat_id: str,
        now: datetime | None = None,
    ) -> bool:
        current_time = now or datetime.now(timezone.utc)
        with self._connect() as connection:
            row = connection.execute(
                "SELECT muted_until FROM chat_state WHERE chat_id = ?",
                (chat_id,),
            ).fetchone()
            if row is None:
                return False
            muted_until = row["muted_until"]
            if muted_until is None:
                return True
            if datetime.fromisoformat(str(muted_until)) > current_time:
                return True
            connection.execute(
                "DELETE FROM chat_state WHERE chat_id = ?",
                (chat_id,),
            )
        return False

    def unmute_chat(self, chat_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM chat_state WHERE chat_id = ?",
                (chat_id,),
            )

    def list_muted_chat_labels(
        self,
        now: datetime | None = None,
    ) -> list[str]:
        current_time = now or datetime.now(timezone.utc)
        now_text = current_time.isoformat()
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM chat_state WHERE muted_until IS NOT NULL AND muted_until <= ?",
                (now_text,),
            )
            rows = connection.execute(
                "SELECT chat_label FROM chat_state ORDER BY updated_at DESC"
            ).fetchall()
        return [str(row["chat_label"]) for row in rows]

    def record_usage(
        self,
        *,
        kind: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        thinking_tokens: int,
        chat_ref: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO usage (
                    timestamp, kind, model, prompt_tokens, completion_tokens,
                    thinking_tokens, chat_ref
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now(timezone.utc).isoformat(),
                    kind,
                    model,
                    prompt_tokens,
                    completion_tokens,
                    thinking_tokens,
                    chat_ref,
                ),
            )

    def usage_summary(self, period: str) -> UsageSummary:
        now = datetime.now(timezone.utc)
        if period == "today":
            since = now.replace(hour=0, minute=0, second=0, microsecond=0)
        elif period == "week":
            since = now - timedelta(days=7)
        elif period == "all":
            since = None
        else:
            raise ValueError("period must be today, week, or all")

        where_clause = "WHERE timestamp >= ?" if since else ""
        parameters = (since.isoformat(),) if since else ()
        totals_query = f"""
            SELECT COUNT(*) AS calls,
                COALESCE(SUM(prompt_tokens), 0) AS prompt_tokens,
                COALESCE(SUM(completion_tokens), 0) AS completion_tokens,
                COALESCE(SUM(thinking_tokens), 0) AS thinking_tokens
            FROM usage {where_clause}
        """
        with self._connect() as connection:
            totals = _usage_totals(
                connection.execute(totals_query, parameters).fetchone()
            )
            by_kind = [
                {"kind": str(row["kind"]), **_usage_totals(row)}
                for row in connection.execute(
                    f"""
                    SELECT kind, COUNT(*) AS calls,
                        SUM(prompt_tokens) AS prompt_tokens,
                        SUM(completion_tokens) AS completion_tokens,
                        SUM(thinking_tokens) AS thinking_tokens
                    FROM usage {where_clause}
                    GROUP BY kind ORDER BY kind
                    """,
                    parameters,
                ).fetchall()
            ]
            by_model = [
                {"model": str(row["model"]), **_usage_totals(row)}
                for row in connection.execute(
                    f"""
                    SELECT model, COUNT(*) AS calls,
                        SUM(prompt_tokens) AS prompt_tokens,
                        SUM(completion_tokens) AS completion_tokens,
                        SUM(thinking_tokens) AS thinking_tokens
                    FROM usage {where_clause}
                    GROUP BY model ORDER BY model
                    """,
                    parameters,
                ).fetchall()
            ]
            top_chats = [
                {
                    "chat_ref": str(row["chat_ref"]),
                    "total_tokens": int(row["total_tokens"]),
                }
                for row in connection.execute(
                    f"""
                    SELECT chat_ref,
                        SUM(prompt_tokens + completion_tokens + thinking_tokens)
                            AS total_tokens
                    FROM usage {where_clause}
                    GROUP BY chat_ref
                    ORDER BY total_tokens DESC LIMIT 5
                    """,
                    parameters,
                ).fetchall()
            ]
        return {
            "total": totals,
            "by_kind": by_kind,
            "by_model": by_model,
            "top_chats": top_chats,
        }

    @staticmethod
    def _upsert_contact(
        connection: sqlite3.Connection,
        jid: str | None,
        lid: str | None,
        username: str | None,
        name: str | None,
    ) -> None:
        rows = connection.execute(
            """
            SELECT id, jid, lid, username, name FROM contacts
            WHERE (? IS NOT NULL AND jid = ?)
                OR (? IS NOT NULL AND lid = ?)
                OR (? IS NOT NULL AND username = ?)
            """,
            (jid, jid, lid, lid, username, username),
        ).fetchall()
        if not rows:
            if name is not None:
                connection.execute(
                    """
                    INSERT INTO contacts (jid, lid, username, name, added_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        jid,
                        lid,
                        username,
                        name,
                        datetime.now(timezone.utc).isoformat(),
                    ),
                )
            return

        primary = next(
            (row for row in rows if jid is not None and row["jid"] == jid),
            next(
                (row for row in rows if lid is not None and row["lid"] == lid),
                next(
                    (
                        row
                        for row in rows
                        if username is not None
                        and row["username"] == username
                    ),
                    rows[0],
                ),
            ),
        )
        duplicate_ids = [
            int(row["id"]) for row in rows if row["id"] != primary["id"]
        ]
        if duplicate_ids:
            placeholders = ",".join("?" for _ in duplicate_ids)
            connection.execute(
                f"DELETE FROM contacts WHERE id IN ({placeholders})",
                duplicate_ids,
            )
        connection.execute(
            """
            UPDATE contacts
            SET jid = ?, lid = ?, username = ?, name = ?
            WHERE id = ?
            """,
            (
                jid or primary["jid"],
                lid or primary["lid"],
                username or primary["username"],
                name or primary["name"],
                primary["id"],
            ),
        )

    def save_contact(
        self,
        jid: str | None,
        lid: str | None,
        name: str,
        username: str | None = None,
    ) -> None:
        normalized_jid, normalized_lid = split_contact_identities(
            [value for value in (jid, lid) if value]
        )
        normalized_username = normalize_contact_username(username)
        if (
            normalized_jid is None
            and normalized_lid is None
            and normalized_username is None
        ):
            raise ValueError("A valid contact identity is required")
        safe_name = sanitize_contact_name(name)
        with self._connect() as connection:
            self._upsert_contact(
                connection,
                normalized_jid,
                normalized_lid,
                normalized_username,
                safe_name,
            )

    def list_contacts(self) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT name, jid FROM contacts ORDER BY name COLLATE NOCASE, id"
            ).fetchall()
        contacts: list[dict[str, str]] = []
        for row in rows:
            jid = str(row["jid"] or "")
            digits = re.sub(r"\D", "", jid.partition("@")[0])
            contacts.append(
                {
                    "name": str(row["name"]),
                    "last_four": digits[-4:] if digits else "",
                }
            )
        return contacts

    def delete_contact(self, name: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                "DELETE FROM contacts WHERE name = ? COLLATE NOCASE",
                (name.strip(),),
            )
            return cursor.rowcount > 0

    def save_incoming(self, message: dict[str, object]) -> bool:
        """Insert an inbound event once; False means it was already recorded."""
        with self._connect() as connection:
            sender_identifiers = [
                str(message.get("sender_jid") or ""),
                str(message.get("sender_lid") or ""),
                str(message.get("sender_id") or ""),
            ]
            sender_ids = message.get("sender_ids")
            if isinstance(sender_ids, (list, tuple)):
                sender_identifiers.extend(str(sender_id) for sender_id in sender_ids)
            sender_jid, sender_lid = split_contact_identities(sender_identifiers)
            self._upsert_contact(connection, sender_jid, sender_lid, None, None)
            text = _strip_owner_marker(str(message["text"]))
            if bool(message["is_group"]):
                label = _safe_group_label(str(message.get("sender_name") or ""))
                text = f"{label}: {text}"
            quoted = message.get("quoted")
            quoted_data = quoted if isinstance(quoted, dict) else {}
            quoted_jid, quoted_lid = split_contact_identities(
                [
                    str(quoted_data.get("sender_jid") or ""),
                    str(quoted_data.get("sender_lid") or ""),
                ]
            )
            quoted_username = normalize_contact_username(
                str(quoted_data.get("username") or "")
            )
            quoted_text_value = quoted_data.get("text")
            quoted_text = (
                str(quoted_text_value)[:1000]
                if quoted_text_value is not None
                else None
            )
            media_type_value = quoted_data.get("media_type")
            allowed_media_types = {
                "text",
                "image",
                "video",
                "audio",
                "sticker",
                "document",
                "other",
            }
            quoted_media_type = (
                str(media_type_value)
                if media_type_value in allowed_media_types
                else "other" if quoted_data else None
            )
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO messages
                    (message_id, chat_id, is_group, sender_id, sender_jid, sender_lid,
                    role, content, created_at, processed, is_owner,
                    quoted_stanza_id, quoted_sender_jid, quoted_sender_lid,
                    quoted_username, quoted_text, quoted_media_type,
                    quoted_is_bot, quoted_is_owner)
                VALUES (?, ?, ?, ?, ?, ?, 'user', ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    message["message_id"],
                    message["chat_id"],
                    int(bool(message["is_group"])),
                    message["sender_id"],
                    sender_jid,
                    sender_lid,
                    text,
                    datetime.now(timezone.utc).isoformat(),
                    int(bool(message.get("is_owner", False))),
                    str(quoted_data.get("stanza_id") or "") or None,
                    quoted_jid,
                    quoted_lid,
                    quoted_username,
                    quoted_text,
                    quoted_media_type,
                    int(bool(message.get("quoted_is_bot", False))),
                    int(bool(message.get("quoted_is_owner", False))),
                ),
            )
            return cursor.rowcount == 1

    def is_processed(self, message_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT processed FROM messages WHERE message_id = ?", (message_id,)
            ).fetchone()
            return row is None or bool(row["processed"])

    def last_bot_reply_at(self, chat_id: str) -> datetime | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT created_at FROM messages
                WHERE chat_id = ? AND is_group = 0 AND role = 'assistant'
                ORDER BY id DESC LIMIT 1
                """,
                (chat_id,),
            ).fetchone()
        return datetime.fromisoformat(row["created_at"]) if row else None

    def count_group_replies_since(self, chat_id: str, since: datetime) -> int:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT COUNT(*) AS reply_count FROM messages
                WHERE chat_id = ? AND is_group = 1 AND role = 'assistant'
                    AND created_at >= ?
                """,
                (chat_id, since.isoformat()),
            ).fetchone()
        return int(row["reply_count"])

    def get_group_active_state(
        self,
        chat_id: str,
        window_minutes: int,
        *,
        now: datetime | None = None,
        exclude_message_id: str | None = None,
    ) -> tuple[str | None, bool, bool]:
        current_time = now or datetime.now(timezone.utc)
        with self._connect() as connection:
            latest_reply = connection.execute(
                """
                SELECT id, created_at, reply_to_sender_id FROM messages
                WHERE chat_id = ? AND is_group = 1 AND role = 'assistant'
                ORDER BY id DESC LIMIT 1
                """,
                (chat_id,),
            ).fetchone()
            if latest_reply is None:
                return None, False, False

            active_sender_id = latest_reply["reply_to_sender_id"]
            if not active_sender_id:
                prior_user = connection.execute(
                    """
                    SELECT sender_id FROM messages
                    WHERE chat_id = ? AND is_group = 1 AND role = 'user' AND id < ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (chat_id, latest_reply["id"]),
                ).fetchone()
                active_sender_id = prior_user["sender_id"] if prior_user else None
            if not active_sender_id:
                return None, False, False

            other_member_message = connection.execute(
                """
                SELECT 1 FROM messages
                WHERE chat_id = ? AND is_group = 1 AND role = 'user'
                    AND sender_id != ? AND id > ? AND message_id != ?
                LIMIT 1
                """,
                (
                    chat_id,
                    active_sender_id,
                    latest_reply["id"],
                    exclude_message_id or "",
                ),
            ).fetchone()

            user_messages = connection.execute(
                """
                SELECT message_id, content, created_at FROM messages
                WHERE chat_id = ? AND is_group = 1 AND role = 'user'
                    AND sender_id = ? AND id > ?
                ORDER BY id
                """,
                (chat_id, active_sender_id, latest_reply["id"]),
            ).fetchall()
            if any(
                is_stop_phrase(row["content"].partition(": ")[2] or row["content"])
                for row in user_messages
                if row["message_id"] != exclude_message_id
            ):
                return None, other_member_message is not None, True

            last_activity = datetime.fromisoformat(latest_reply["created_at"])
            for row in user_messages:
                if row["message_id"] == exclude_message_id:
                    continue
                last_activity = max(
                    last_activity,
                    datetime.fromisoformat(row["created_at"]),
                )

        elapsed = current_time - last_activity
        if not timedelta(0) <= elapsed <= timedelta(minutes=window_minutes):
            return None, other_member_message is not None, False
        return (
            str(active_sender_id),
            other_member_message is not None,
            False,
        )

    def get_group_active_sender(
        self,
        chat_id: str,
        window_minutes: int,
        *,
        now: datetime | None = None,
        exclude_message_id: str | None = None,
    ) -> str | None:
        active_sender, _, _ = self.get_group_active_state(
            chat_id,
            window_minutes,
            now=now,
            exclude_message_id=exclude_message_id,
        )
        return active_sender

    def last_message_at(
        self, chat_id: str, exclude_message_id: str | None = None
    ) -> datetime | None:
        query = """
            SELECT created_at FROM messages
            WHERE chat_id = ? AND is_group = 0
        """
        parameters: tuple[str, ...] = (chat_id,)
        if exclude_message_id is not None:
            query += " AND message_id != ?"
            parameters += (exclude_message_id,)
        query += " ORDER BY id DESC LIMIT 1"
        with self._connect() as connection:
            row = connection.execute(query, parameters).fetchone()
        return datetime.fromisoformat(row["created_at"]) if row else None

    def private_reply_needs_quote(
        self,
        chat_id: str,
        triggering_message_id: str,
        conversation_gap_minutes: int,
    ) -> bool:
        with self._connect() as connection:
            trigger = connection.execute(
                """
                SELECT id, created_at FROM messages
                WHERE chat_id = ? AND is_group = 0 AND role = 'user'
                    AND message_id = ?
                """,
                (chat_id, triggering_message_id),
            ).fetchone()
            if trigger is None:
                return False

            previous_reply = connection.execute(
                """
                SELECT id, created_at FROM messages
                WHERE chat_id = ? AND is_group = 0 AND role = 'assistant'
                    AND id < ?
                ORDER BY id DESC LIMIT 1
                """,
                (chat_id, trigger["id"]),
            ).fetchone()
            previous_reply_id = int(previous_reply["id"]) if previous_reply else 0
            unanswered_message = connection.execute(
                """
                SELECT 1 FROM messages
                WHERE chat_id = ? AND is_group = 0 AND role = 'user'
                    AND id < ? AND id > ?
                LIMIT 1
                """,
                (chat_id, trigger["id"], previous_reply_id),
            ).fetchone()
            later_message = connection.execute(
                """
                SELECT 1 FROM messages
                WHERE chat_id = ? AND is_group = 0 AND role = 'user'
                    AND id > ?
                LIMIT 1
                """,
                (chat_id, trigger["id"]),
            ).fetchone()

        if unanswered_message or later_message:
            return True
        if previous_reply is None:
            return False
        trigger_time = datetime.fromisoformat(trigger["created_at"])
        reply_time = datetime.fromisoformat(previous_reply["created_at"])
        return trigger_time - reply_time > timedelta(minutes=conversation_gap_minutes)

    def has_stop_phrase_since(self, chat_id: str, since: datetime) -> bool:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT content FROM messages
                WHERE chat_id = ? AND is_group = 0 AND role = 'user' AND created_at > ?
                ORDER BY id DESC
                """,
                (chat_id, since.isoformat()),
            ).fetchall()
        return any(is_stop_phrase(row["content"]) for row in rows)

    def mark_processed(self, message_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE messages SET processed = 1, processing = 0 WHERE message_id = ?",
                (message_id,),
            )

    def claim_message(self, message_id: str) -> bool:
        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE messages SET processing = 1
                WHERE message_id = ? AND role = 'user' AND processed = 0 AND processing = 0
                """,
                (message_id,),
            )
            return cursor.rowcount == 1

    def release_message(self, message_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                UPDATE messages SET processing = 0
                WHERE message_id = ? AND role = 'user' AND processed = 0
                """,
                (message_id,),
            )

    def get_group_reply_state(
        self,
        chat_id: str,
        since: datetime,
        active_window_seconds: int | None = None,
    ) -> dict[str, object]:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT auto_reply_enabled, last_bot_message_at, active_until
                FROM group_reply_state WHERE chat_id = ?
                """,
                (chat_id,),
            ).fetchone()
            if row is None or not row["last_bot_message_at"]:
                latest_reply = connection.execute(
                    """
                    SELECT created_at FROM messages
                    WHERE chat_id = ? AND is_group = 1 AND role = 'assistant'
                    ORDER BY id DESC LIMIT 1
                    """,
                    (chat_id,),
                ).fetchone()
                if latest_reply is not None:
                    last_bot_message_at = datetime.fromisoformat(
                        str(latest_reply["created_at"])
                    )
                    active_until = (
                        last_bot_message_at
                        + timedelta(seconds=active_window_seconds)
                        if active_window_seconds is not None
                        else None
                    )
                    if row is None:
                        connection.execute(
                            """
                            INSERT INTO group_reply_state (
                                chat_id, auto_reply_enabled, last_bot_message_at,
                                active_until
                            ) VALUES (?, 1, ?, ?)
                            """,
                            (
                                chat_id,
                                last_bot_message_at.isoformat(),
                                active_until.isoformat() if active_until else None,
                            ),
                        )
                    else:
                        connection.execute(
                            """
                            UPDATE group_reply_state
                            SET last_bot_message_at = ?, active_until = ?
                            WHERE chat_id = ?
                            """,
                            (
                                last_bot_message_at.isoformat(),
                                active_until.isoformat() if active_until else None,
                                chat_id,
                            ),
                        )
                    row = connection.execute(
                        """
                        SELECT auto_reply_enabled, last_bot_message_at, active_until
                        FROM group_reply_state WHERE chat_id = ?
                        """,
                        (chat_id,),
                    ).fetchone()
            connection.execute(
                """
                DELETE FROM group_auto_reply_events
                WHERE chat_id = ? AND sent_at < ?
                """,
                (chat_id, since.isoformat()),
            )
            auto_reply_count = connection.execute(
                """
                SELECT COUNT(*) AS reply_count FROM group_auto_reply_events
                WHERE chat_id = ? AND sent_at >= ?
                """,
                (chat_id, since.isoformat()),
            ).fetchone()

        return {
            "auto_reply_enabled": (
                bool(row["auto_reply_enabled"]) if row is not None else True
            ),
            "last_bot_message_at": (
                datetime.fromisoformat(str(row["last_bot_message_at"]))
                if row is not None and row["last_bot_message_at"]
                else None
            ),
            "active_until": (
                datetime.fromisoformat(str(row["active_until"]))
                if row is not None and row["active_until"]
                else None
            ),
            "auto_replies_last_hour": int(auto_reply_count["reply_count"]),
        }

    def set_group_auto_reply_enabled(self, chat_id: str, enabled: bool) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO group_reply_state (chat_id, auto_reply_enabled)
                VALUES (?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    auto_reply_enabled = excluded.auto_reply_enabled
                """,
                (chat_id, int(enabled)),
            )

    def end_group_active_window(self, chat_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE group_reply_state SET active_until = NULL WHERE chat_id = ?",
                (chat_id,),
            )

    def add_assistant_message(
        self,
        chat_id: str,
        is_group: bool,
        content: str,
        reply_to_sender_id: str | None = None,
        *,
        active_window_seconds: int | None = None,
        unsolicited: bool = False,
    ) -> None:
        now = datetime.now(timezone.utc)
        now_text = now.isoformat()
        active_until = (
            (now + timedelta(seconds=active_window_seconds)).isoformat()
            if is_group and active_window_seconds is not None
            else None
        )
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages
                    (message_id, chat_id, is_group, sender_id, role, content, created_at,
                    processed, reply_to_sender_id)
                VALUES (?, ?, ?, 'bot', 'assistant', ?, ?, 1, ?)
                """,
                (
                    f"assistant:{chat_id}:{uuid4().hex}",
                    chat_id,
                    int(is_group),
                    content,
                    now_text,
                    reply_to_sender_id,
                ),
            )
            if is_group:
                connection.execute(
                    """
                    INSERT INTO group_reply_state (
                        chat_id, auto_reply_enabled, last_bot_message_at, active_until
                    )
                    VALUES (?, 1, ?, ?)
                    ON CONFLICT(chat_id) DO UPDATE SET
                        last_bot_message_at = excluded.last_bot_message_at,
                        active_until = excluded.active_until
                    """,
                    (chat_id, now_text, active_until),
                )
                if unsolicited:
                    connection.execute(
                        """
                        INSERT INTO group_auto_reply_events (chat_id, sent_at)
                        VALUES (?, ?)
                        """,
                        (chat_id, now_text),
                    )

    def history(
        self,
        chat_id: str,
        is_group: bool,
        limit: int | None,
        pending_message_id: str | None = None,
    ) -> list[dict[str, str]]:
        query = """
            SELECT role, content, is_owner, quoted_text, quoted_media_type,
                quoted_is_bot, quoted_is_owner,
                (
                    SELECT name FROM contacts
                    WHERE contacts.jid = messages.sender_jid
                        OR contacts.lid = messages.sender_lid
                    LIMIT 1
                ) AS contact_name,
                (
                    SELECT name FROM contacts
                    WHERE contacts.jid = messages.quoted_sender_jid
                        OR contacts.lid = messages.quoted_sender_lid
                        OR contacts.username = messages.quoted_username
                    LIMIT 1
                ) AS quoted_contact_name
            FROM messages
            WHERE chat_id = ? AND is_group = ?
                AND (processed = 1 OR message_id = ?)
            ORDER BY id DESC
        """
        parameters: tuple[object, ...] = (
            chat_id,
            int(is_group),
            pending_message_id,
        )
        if limit is not None:
            query += " LIMIT ?"
            parameters += (limit,)
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            {
                "role": str(row["role"]),
                "content": (
                    _history_content(row, is_group)
                    if row["role"] == "user"
                    else str(row["content"])
                ),
            }
            for row in reversed(rows)
        ]

    def group_conversation_history(
        self,
        chat_id: str,
        sender_id: str,
        limit: int | None,
        pending_message_id: str | None = None,
    ) -> list[dict[str, str]]:
        query = """
            SELECT role, content, is_owner, quoted_text, quoted_media_type,
                quoted_is_bot, quoted_is_owner,
                (
                    SELECT name FROM contacts
                    WHERE contacts.jid = messages.sender_jid
                        OR contacts.lid = messages.sender_lid
                    LIMIT 1
                ) AS contact_name,
                (
                    SELECT name FROM contacts
                    WHERE contacts.jid = messages.quoted_sender_jid
                        OR contacts.lid = messages.quoted_sender_lid
                        OR contacts.username = messages.quoted_username
                    LIMIT 1
                ) AS quoted_contact_name
            FROM messages
            WHERE chat_id = ? AND is_group = 1
                AND (
                    (role = 'user' AND sender_id = ?)
                    OR (role = 'assistant' AND reply_to_sender_id = ?)
                )
                AND (processed = 1 OR message_id = ?)
            ORDER BY id DESC
        """
        parameters: tuple[object, ...] = (
            chat_id,
            sender_id,
            sender_id,
            pending_message_id,
        )
        if limit is not None:
            query += " LIMIT ?"
            parameters += (limit,)
        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            {
                "role": str(row["role"]),
                "content": (
                    _history_content(row, True)
                    if row["role"] == "user"
                    else str(row["content"])
                ),
            }
            for row in reversed(rows)
        ]

    def memory_records(
        self,
        chat_id: str,
        is_group: bool,
        *,
        sender_id: str | None = None,
        pending_message_id: str | None = None,
        through_message_id: str | None = None,
    ) -> list[dict[str, object]]:
        query = """
            SELECT id, message_id, role, content, is_owner, sender_id,
                quoted_text, quoted_media_type, quoted_is_bot, quoted_is_owner,
                (
                    SELECT name FROM contacts
                    WHERE contacts.jid = messages.sender_jid
                        OR contacts.lid = messages.sender_lid
                    LIMIT 1
                ) AS contact_name,
                (
                    SELECT name FROM contacts
                    WHERE contacts.jid = messages.quoted_sender_jid
                        OR contacts.lid = messages.quoted_sender_lid
                        OR contacts.username = messages.quoted_username
                    LIMIT 1
                ) AS quoted_contact_name,
                reply_to_sender_id, created_at
            FROM messages
            WHERE chat_id = ? AND is_group = ?
                AND (processed = 1 OR message_id = ?)
        """
        parameters: tuple[object, ...] = (
            chat_id,
            int(is_group),
            pending_message_id,
        )
        if is_group and sender_id is not None:
            query += """
                AND (
                    (role = 'user' AND sender_id = ?)
                    OR (role = 'assistant' AND reply_to_sender_id = ?)
                )
            """
            parameters += (sender_id, sender_id)
        if through_message_id is not None:
            query += """
                AND id <= (
                    SELECT id FROM messages WHERE message_id = ?
                )
            """
            parameters += (through_message_id,)
        query += " ORDER BY id"

        with self._connect() as connection:
            rows = connection.execute(query, parameters).fetchall()
        return [
            {
                "id": int(row["id"]),
                "message_id": str(row["message_id"]),
                "role": str(row["role"]),
                "content": (
                    _history_content(row, is_group)
                    if row["role"] == "user"
                    else str(row["content"])
                ),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]

    def count_user_messages(
        self,
        chat_id: str,
        through_message_id: str | None = None,
    ) -> int:
        query = (
            "SELECT COUNT(*) AS message_count FROM messages "
            "WHERE chat_id = ? AND role = 'user'"
        )
        parameters: tuple[str, ...] = (chat_id,)
        if through_message_id is not None:
            query += " AND id <= (SELECT id FROM messages WHERE message_id = ?)"
            parameters += (through_message_id,)
        with self._connect() as connection:
            row = connection.execute(query, parameters).fetchone()
        return int(row["message_count"])

    def get_chat_summary(self, chat_id: str) -> dict[str, str] | None:
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT summary, last_message_id, updated_at
                FROM chat_summaries WHERE chat_id = ?
                """,
                (chat_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "summary": str(row["summary"]),
            "last_message_id": str(row["last_message_id"]),
            "updated_at": str(row["updated_at"]),
        }

    def save_chat_summary(
        self,
        chat_id: str,
        summary: str,
        last_message_id: str,
    ) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO chat_summaries (
                    chat_id, summary, last_message_id, updated_at
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT(chat_id) DO UPDATE SET
                    summary = excluded.summary,
                    last_message_id = excluded.last_message_id,
                    updated_at = excluded.updated_at
                """,
                (
                    chat_id,
                    summary,
                    last_message_id,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )

    def get_chat_facts(self, chat_id: str) -> list[dict[str, object]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, fact, created_at, updated_at FROM chat_facts
                WHERE chat_id = ? ORDER BY id
                """,
                (chat_id,),
            ).fetchall()
        return [
            {
                "id": int(row["id"]),
                "fact": str(row["fact"]),
                "created_at": str(row["created_at"]),
                "updated_at": str(row["updated_at"]),
            }
            for row in rows
        ]

    def replace_chat_facts(
        self,
        chat_id: str,
        facts: list[str],
        limit: int = 40,
    ) -> None:
        unique_facts: list[str] = []
        seen: set[str] = set()
        for fact in facts:
            normalized = " ".join(fact.split()).casefold()
            if normalized and normalized not in seen:
                unique_facts.append(" ".join(fact.split()))
                seen.add(normalized)
            if len(unique_facts) >= limit:
                break

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            connection.execute(
                "DELETE FROM chat_facts WHERE chat_id = ?",
                (chat_id,),
            )
            connection.executemany(
                """
                INSERT INTO chat_facts (chat_id, fact, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                [(chat_id, fact, now, now) for fact in unique_facts],
            )

    def add_chat_fact(
        self,
        chat_id: str,
        fact: str,
        limit: int = 40,
        speaker_label: str | None = None,
    ) -> bool:
        normalized = " ".join(fact.split())
        if not normalized:
            return False
        if speaker_label is not None:
            label = _safe_group_label(speaker_label) if speaker_label.strip() else "Owner"
            normalized = f"{label}: {normalized}"
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            existing_facts = connection.execute(
                "SELECT fact FROM chat_facts WHERE chat_id = ?",
                (chat_id,),
            ).fetchall()
            if any(
                str(row["fact"]).casefold() == normalized.casefold()
                for row in existing_facts
            ):
                return False
            connection.execute(
                """
                INSERT INTO chat_facts (chat_id, fact, created_at, updated_at)
                VALUES (?, ?, ?, ?)
                """,
                (chat_id, normalized, now, now),
            )
            connection.execute(
                """
                DELETE FROM chat_facts WHERE chat_id = ? AND id NOT IN (
                    SELECT id FROM chat_facts WHERE chat_id = ?
                    ORDER BY id DESC LIMIT ?
                )
                """,
                (chat_id, chat_id, limit),
            )
        return True

    def delete_chat_fact_at(self, chat_id: str, position: int) -> bool:
        if position < 1:
            return False
        with self._connect() as connection:
            row = connection.execute(
                """
                SELECT id FROM chat_facts WHERE chat_id = ?
                ORDER BY id LIMIT 1 OFFSET ?
                """,
                (chat_id, position - 1),
            ).fetchone()
            if row is None:
                return False
            connection.execute(
                "DELETE FROM chat_facts WHERE chat_id = ? AND id = ?",
                (chat_id, int(row["id"])),
            )
        return True

    def clear_chat_memory(self, chat_id: str) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM chat_facts WHERE chat_id = ?", (chat_id,))
            connection.execute(
                "DELETE FROM chat_summaries WHERE chat_id = ?",
                (chat_id,),
            )
