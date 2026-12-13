"""Who may use the bot: chats that opened it through the invitation link
t.me/<bot>?start=<ACCESS_CODE>. Everyone else gets a polite refusal and costs
nothing, because their messages never reach the model."""

import re
import secrets
from datetime import datetime, timezone
from pathlib import Path

from shop_agent.db import DB_PATH, connect

# Telegram allows these characters in a /start link, up to 64 of them.
_CODE = re.compile(r"[A-Za-z0-9_-]{8,64}")


def valid_code(code: str) -> bool:
    return bool(_CODE.fullmatch(code or ""))


def code_matches(given: str, expected: str) -> bool:
    """Constant-time comparison, so response timing reveals nothing about the code."""
    return secrets.compare_digest(given.encode(), expected.encode())


def allow(chat_id: int | str, path: Path | str = DB_PATH) -> None:
    conn = connect(path)
    try:
        conn.execute(
            "INSERT OR IGNORE INTO allowed_chats (chat_id, allowed_at) VALUES (?, ?)",
            (str(chat_id), datetime.now(timezone.utc).isoformat(timespec="seconds")),
        )
        conn.commit()
    finally:
        conn.close()


def is_allowed(chat_id: int | str, path: Path | str = DB_PATH) -> bool:
    conn = connect(path)
    try:
        row = conn.execute("SELECT 1 FROM allowed_chats WHERE chat_id = ?", (str(chat_id),)).fetchone()
    finally:
        conn.close()
    return row is not None
