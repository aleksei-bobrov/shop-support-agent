"""Telegram front end.

Long polling: the bot keeps asking Telegram for new messages, so the server
needs no domain, certificate or open port.

Run from the project root:

    python -m shop_agent.telegram_bot

Only one copy may poll a bot token at a time: stop the local bot before the
VPS service starts, or use a second bot for local testing.
"""

import asyncio
import logging
import os
import time
import uuid

from telegram import Update
from telegram.constants import ChatAction
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from shop_agent import limits
from shop_agent.agent import Reply, ask
from shop_agent.db import connect, create_schema
from shop_agent.demo_data import demo_orders_text

log = logging.getLogger("shop_bot")

WELCOME = (
    "Hi! I'm the support assistant of Fernhollow Outdoor, a demo shop.\n\n"
    "Ask me about shipping, returns or our products, for example "
    "\"How long do refunds take?\" or \"Can I return socks?\" "
    "I can also check an order or start a return: send /orders for demo orders to try.\n\n"
    "Send /reset to start a new conversation."
)
ERROR_REPLY = "Sorry, something went wrong on my side. Please try again in a moment."
EMPTY_REPLY = "Sorry, I couldn't put an answer together. Could you rephrase your question?"
LIMIT_REPLIES = {
    "chat": "You've reached today's message limit for this demo. Please come back tomorrow.",
    "total": "The demo has reached its message limit for today. Please try again tomorrow.",
}
TELEGRAM_LIMIT = 4000  # Telegram allows 4,096 characters per message


def format_reply(reply: Reply) -> str:
    """Plain text (no Telegram markdown to escape): the answer, then its sources."""
    text = reply.text or EMPTY_REPLY
    if reply.sources:
        lines = "\n".join(f"• [S{s['id']}] {s['title']} › {s['section']}" for s in reply.sources)
        text += f"\n\nSources:\n{lines}"
    return text[:TELEGRAM_LIMIT]


def session_id(chat_id: int, chat_data: dict) -> str:
    """One conversation per chat; /reset swaps the suffix to start a fresh one."""
    thread = chat_data.setdefault("thread", uuid.uuid4().hex[:8])
    return f"tg-{chat_id}-{thread}"


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(WELCOME)


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.chat_data["thread"] = uuid.uuid4().hex[:8]
    await update.message.reply_text("New conversation started.")


async def show_orders(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(demo_orders_text())


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    blocked = limits.check_and_count(chat_id)
    if blocked:
        log.info("chat %s: over the %s daily limit", chat_id, blocked)
        await update.message.reply_text(LIMIT_REPLIES[blocked])
        return

    await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
    started = time.monotonic()
    try:
        # The agent is synchronous; run it in a thread so the bot stays responsive.
        reply = await asyncio.to_thread(
            ask, session_id(chat_id, context.chat_data), update.message.text, chat_id=str(chat_id)
        )
    except Exception:
        log.exception("agent failed for chat %s", chat_id)
        await update.message.reply_text(ERROR_REPLY)
        return

    # Log what happened, not what was said: no message text in the server logs.
    log.info(
        "chat %s: tools=%s sources=%s cost=$%.5f time=%.1fs",
        chat_id, [name for name, _ in reply.tool_calls], [s["id"] for s in reply.sources],
        reply.cost, time.monotonic() - started,
    )
    await update.message.reply_text(format_reply(reply))


async def _announce(app: Application) -> None:
    log.info("Bot @%s is running: https://t.me/%s", app.bot.username, app.bot.username)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # hide one log line per poll

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()  # .env is loaded by shop_agent.llm
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set in .env")

    conn = connect()
    create_schema(conn)  # make sure daily_usage exists
    conn.close()

    app = Application.builder().token(token).post_init(_announce).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CommandHandler("orders", show_orders))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
