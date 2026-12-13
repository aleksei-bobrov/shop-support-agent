"""Daily message limits.

The bot is open to anyone who finds it on Telegram, so these limits cap what
strangers (or a script) can spend. A message over the limit gets a polite reply
and never reaches the model. The OpenRouter key's credit limit is the last
line of defense.

Set them in .env: DAILY_LIMIT_PER_CHAT (default 50), DAILY_LIMIT_TOTAL (default 500).
"""

import os
from datetime import date
from pathlib import Path

from shop_agent.db import DB_PATH, connect


def _setting(name: str, default: int) -> int:
    # Read at call time, after .env has been loaded.
    return int(os.environ.get(name, "").strip() or default)


def check_and_count(chat_id: int | str, path: Path | str = DB_PATH, today: date | None = None,
                    per_chat: int | None = None, total: int | None = None) -> str | None:
    """Count one message from chat_id.

    Returns None if the message may go to the agent, "chat" if this chat used up
    today's limit, or "total" if all chats together did. Refused messages are not counted.
    """
    day = (today or date.today()).isoformat()
    per_chat = _setting("DAILY_LIMIT_PER_CHAT", 50) if per_chat is None else per_chat
    total = _setting("DAILY_LIMIT_TOTAL", 500) if total is None else total

    conn = connect(path)
    try:
        mine = conn.execute(
            "SELECT count FROM daily_usage WHERE day = ? AND chat_id = ?", (day, str(chat_id))
        ).fetchone()
        everyone = conn.execute(
            "SELECT COALESCE(SUM(count), 0) FROM daily_usage WHERE day = ?", (day,)
        ).fetchone()[0]
        if mine and mine[0] >= per_chat:
            return "chat"
        if everyone >= total:
            return "total"
        conn.execute(
            "INSERT INTO daily_usage (day, chat_id, count) VALUES (?, ?, 1) "
            "ON CONFLICT (day, chat_id) DO UPDATE SET count = count + 1",
            (day, str(chat_id)),
        )
        conn.commit()
        return None
    finally:
        conn.close()
