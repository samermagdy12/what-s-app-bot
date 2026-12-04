import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator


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
                    processed INTEGER NOT NULL DEFAULT 1 CHECK (processed IN (0, 1))
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_messages_chat "
                "ON messages(chat_id, is_group, id)"
            )

    def save_incoming(self, message: dict[str, object]) -> bool:
        """Insert an inbound event once; False means it was already recorded."""
        with self._connect() as connection:
            text = str(message["text"])
            if bool(message["is_group"]) and message.get("sender_name"):
                text = f"{message['sender_name']}: {text}"
            cursor = connection.execute(
                """
                INSERT OR IGNORE INTO messages
                    (message_id, chat_id, is_group, sender_id, role, content, created_at, processed)
                VALUES (?, ?, ?, ?, 'user', ?, ?, 0)
                """,
                (
                    message["message_id"],
                    message["chat_id"],
                    int(bool(message["is_group"])),
                    message["sender_id"],
                    text,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            return cursor.rowcount == 1

    def is_processed(self, message_id: str) -> bool:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT processed FROM messages WHERE message_id = ?", (message_id,)
            ).fetchone()
            return row is None or bool(row["processed"])

    def mark_processed(self, message_id: str) -> None:
        with self._connect() as connection:
            connection.execute(
                "UPDATE messages SET processed = 1 WHERE message_id = ?", (message_id,)
            )

    def add_assistant_message(self, chat_id: str, is_group: bool, content: str) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO messages
                    (message_id, chat_id, is_group, sender_id, role, content, created_at, processed)
                VALUES (?, ?, ?, 'bot', 'assistant', ?, ?, 1)
                """,
                (
                    f"assistant:{chat_id}:{datetime.now(timezone.utc).timestamp()}",
                    chat_id,
                    int(is_group),
                    content,
                    datetime.now(timezone.utc).isoformat(),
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
                SELECT role, content FROM messages
                WHERE chat_id = ? AND is_group = ?
                    AND (processed = 1 OR message_id = ?)
                ORDER BY id DESC LIMIT ?
                """,
                (chat_id, int(is_group), pending_message_id, limit),
            ).fetchall()
        return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]
