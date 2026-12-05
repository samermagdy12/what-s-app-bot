import hashlib
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, TypedDict
from uuid import uuid4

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


def _history_content(row: sqlite3.Row, is_group: bool) -> str:
    content = _strip_owner_marker(str(row["content"]))
    if is_group and ": " in content:
        label, separator, body = content.partition(": ")
        if _safe_group_label(label) == "Member":
            content = f"Member{separator}{body}"
    if bool(row["is_owner"]):
        return f"[OWNER] {content}".strip()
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
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    processed INTEGER NOT NULL DEFAULT 1 CHECK (processed IN (0, 1)),
                    processing INTEGER NOT NULL DEFAULT 0 CHECK (processing IN (0, 1)),
                    is_owner INTEGER NOT NULL DEFAULT 0 CHECK (is_owner IN (0, 1))
                )
                """
            )
            columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(messages)").fetchall()
            }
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

    def save_incoming(self, message: dict[str, object]) -> bool:
        """Insert an inbound event once; False means it was already recorded."""
        with self._connect() as connection:
            text = _strip_owner_marker(str(message["text"]))
            if bool(message["is_group"]):
                label = _safe_group_label(str(message.get("sender_name") or ""))
                text = f"{label}: {text}"
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO messages
                    (message_id, chat_id, is_group, sender_id, role, content,
                    created_at, processed, is_owner)
                VALUES (?, ?, ?, ?, 'user', ?, ?, 0, ?)
                """,
                (
                    message["message_id"],
                    message["chat_id"],
                    int(bool(message["is_group"])),
                    message["sender_id"],
                    text,
                    datetime.now(timezone.utc).isoformat(),
                    int(bool(message.get("is_owner", False))),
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

    def add_assistant_message(
        self,
        chat_id: str,
        is_group: bool,
        content: str,
        reply_to_sender_id: str | None = None,
    ) -> None:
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
                    datetime.now(timezone.utc).isoformat(),
                    reply_to_sender_id,
                ),
            )

    def history(
        self,
        chat_id: str,
        is_group: bool,
        limit: int,
        pending_message_id: str | None = None,
    ) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content, is_owner FROM messages
                WHERE chat_id = ? AND is_group = ?
                    AND (processed = 1 OR message_id = ?)
                ORDER BY id DESC LIMIT ?
                """,
                (chat_id, int(is_group), pending_message_id, limit),
            ).fetchall()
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
        limit: int,
        pending_message_id: str | None = None,
    ) -> list[dict[str, str]]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT role, content, is_owner FROM messages
                WHERE chat_id = ? AND is_group = 1
                    AND (
                        (role = 'user' AND sender_id = ?)
                        OR (role = 'assistant' AND reply_to_sender_id = ?)
                    )
                    AND (processed = 1 OR message_id = ?)
                ORDER BY id DESC LIMIT ?
                """,
                (chat_id, sender_id, sender_id, pending_message_id, limit),
            ).fetchall()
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
