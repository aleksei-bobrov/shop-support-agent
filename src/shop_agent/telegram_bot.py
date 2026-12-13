"""Telegram front end.

Customers talk to the bot in private chats. Handoff tickets go to the support
chat (SUPPORT_CHAT_ID): a channel where the bot is an administrator, or a group.
Staff answer there with /reply <ticket> <text> and close with /resolve <ticket>.
While a ticket is open, the customer's messages go there instead of the agent.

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
import re
import time
import uuid

from telegram import Chat, Message, Update
from telegram.constants import ChatAction
from telegram.error import TelegramError
from telegram.ext import Application, CommandHandler, ContextTypes, MessageHandler, filters

from shop_agent import handoffs, limits
from shop_agent.agent import Reply, ask
from shop_agent.db import connect, create_schema
from shop_agent.demo_data import demo_orders_text

log = logging.getLogger("shop_bot")

WELCOME = (
    "Hi! I'm the support assistant of Fernhollow Outdoor, a demo shop.\n\n"
    "Ask me about shipping, returns or our products, for example "
    "\"How long do refunds take?\" or \"Can I return socks?\" "
    "I can also check an order or start a return: send /orders for demo orders to try. "
    "If you'd rather talk to a person, just say so.\n\n"
    "Send /reset to start a new conversation, or /debug to see which tools I use for each answer."
)
ERROR_REPLY = ("Sorry, something went wrong on my side. I've passed your message to our team "
               "(ticket {ticket}); a person will continue here.")
EMPTY_REPLY = "Sorry, I couldn't put an answer together. Could you rephrase your question?"
LIMIT_REPLIES = {
    "chat": "You've reached today's message limit for this demo. Please come back tomorrow.",
    "total": "The demo has reached its message limit for today. Please try again tomorrow.",
}
RELAYED = "Passed to our team (ticket {ticket}). They'll answer you here."
STAFF_PREFIX = "Fernhollow team: "
RESOLVED_NOTE = "Our team has closed ticket {ticket}. I'm the assistant again: ask me anything."
CHANNEL_HELP = "Commands: /reply <ticket> <text>, /resolve <ticket>, /chatid"
NOT_SUPPORT_CHAT = ("I ignored that: {why}. Post /chatid here to get this chat's ID, put it in "
                    ".env as SUPPORT_CHAT_ID and restart the bot.")
TELEGRAM_LIMIT = 4000  # Telegram allows 4,096 characters per message
_COMMAND = re.compile(r"^/(\w+)(?:@\w+)?\s*(.*)$", re.S)


def format_reply(reply: Reply) -> str:
    """Plain text (no Telegram markdown to escape): the answer, then its sources."""
    text = reply.text or EMPTY_REPLY
    if reply.sources:
        lines = "\n".join(f"• [S{s['id']}] {s['title']} › {s['section']}" for s in reply.sources)
        text += f"\n\nSources:\n{lines}"
    return text[:TELEGRAM_LIMIT]


def _outcome(tool: str, result: str) -> str:
    """A tool result in a few words: its code (NOT_VERIFIED, RETURN_CREATED...) or what it found."""
    code = re.match(r"([A-Z_]+):", result)
    if code:
        return code.group(1)
    if tool == "search_policies":
        return "found " + ", ".join(f"S{n}" for n in re.findall(r"^\[S(\d+)\]", result, re.M))
    if tool == "lookup_order":
        return "order found"
    return result[:60]


def debug_line(reply: Reply, seconds: float) -> str:
    """What /debug adds under an answer: each tool call with its result, then cost and time.
    The email argument is hidden, so a screenshot of the chat doesn't show it."""
    lines = []
    for i, (tool, args) in enumerate(reply.tool_calls):
        shown = ", ".join(f"{key}={'(hidden)' if key == 'email' else repr(value)}" for key, value in args.items())
        result = reply.tool_results[i][1] if i < len(reply.tool_results) else ""
        lines.append(f"{tool}({shown}) → {_outcome(tool, result)}")
    lines.append(f"cost ${reply.cost:.5f}, {seconds:.1f} s")
    return "Debug:\n" + "\n".join(lines)


def session_id(chat_id: int, chat_data: dict) -> str:
    """One conversation per chat; /reset swaps the suffix to start a fresh one."""
    thread = chat_data.setdefault("thread", uuid.uuid4().hex[:8])
    return f"tg-{chat_id}-{thread}"


def parse_staff_command(text: str) -> tuple[str, str, str] | None:
    """'/reply t-3f9a Hello there' -> ('reply', 'T-3F9A', 'Hello there'); None if not a command."""
    match = _COMMAND.match((text or "").strip())
    if not match:
        return None
    command, rest = match.group(1).lower(), match.group(2).strip()
    parts = rest.split(maxsplit=1)  # the ticket, then the message, which may span lines
    ticket = parts[0] if parts else ""
    body = parts[1].strip() if len(parts) > 1 else ""
    return command, ticket.upper(), body


def is_support_chat(chat: Chat, support: str | None) -> bool:
    """SUPPORT_CHAT_ID may be the numeric ID (-100...) or a public @username."""
    if not support:
        return False
    if str(chat.id) == support:
        return True
    return bool(chat.username) and f"@{chat.username}".lower() == support.lower()


def _chat_ref(value: str) -> int | str:
    return int(value) if value.lstrip("-").isdigit() else value


async def send_to_support(context: ContextTypes.DEFAULT_TYPE, text: str) -> bool:
    support = context.bot_data.get("support_chat")
    if not support:
        log.warning("SUPPORT_CHAT_ID is not set; a support message was not posted")
        return False
    try:
        await context.bot.send_message(_chat_ref(support), text[:TELEGRAM_LIMIT])
        return True
    except TelegramError:
        log.exception("could not post to the support channel")
        return False


async def post_ticket(context: ContextTypes.DEFAULT_TYPE, ticket_id: str) -> None:
    ticket = handoffs.get_ticket(ticket_id)
    if ticket:
        await send_to_support(context, handoffs.format_ticket(ticket))


# Customers, in private chats

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(WELCOME)


async def reset(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.chat_data["thread"] = uuid.uuid4().hex[:8]
    # Starting over also ends a handoff, so a tester is never stuck waiting for staff.
    ticket = handoffs.open_ticket_for_chat(str(update.effective_chat.id))
    if ticket and handoffs.resolve(ticket["ticket_id"]):
        await send_to_support(context, f"{ticket['ticket_id']} · the customer started over with /reset; ticket closed.")
    await update.message.reply_text("New conversation started.")


async def show_orders(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(demo_orders_text())


async def toggle_debug(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    context.chat_data["debug"] = not context.chat_data.get("debug", False)
    if context.chat_data["debug"]:
        await update.message.reply_text("Debug on: each answer now ends with the tools I called, "
                                        "what they returned, the cost and the time. /debug again turns it off.")
    else:
        await update.message.reply_text("Debug off.")


async def on_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    chat_id = update.effective_chat.id
    text = update.message.text
    blocked = limits.check_and_count(chat_id)
    if blocked:
        log.info("chat %s: over the %s daily limit", chat_id, blocked)
        await update.message.reply_text(LIMIT_REPLIES[blocked])
        return

    # While a ticket is open a person handles the chat: relay instead of answering.
    ticket = handoffs.open_ticket_for_chat(str(chat_id))
    if ticket and context.bot_data.get("support_chat"):
        await send_to_support(context, f"{ticket['ticket_id']} · customer: {text}")
        await update.message.reply_text(RELAYED.format(ticket=ticket["ticket_id"]))
        return

    await context.bot.send_chat_action(chat_id, ChatAction.TYPING)
    started = time.monotonic()
    sid = session_id(chat_id, context.chat_data)
    try:
        # The agent is synchronous; run it in a thread so the bot stays responsive.
        reply = await asyncio.to_thread(ask, sid, text, chat_id=str(chat_id))
    except Exception:
        log.exception("agent failed for chat %s", chat_id)
        ticket_id = handoffs.create_ticket(
            chat_id=str(chat_id), session_id=sid, reason="error",
            issue="The assistant failed while answering the last message.",
            transcript=[("customer", text)],
        )
        await post_ticket(context, ticket_id)
        await update.message.reply_text(ERROR_REPLY.format(ticket=ticket_id))
        return

    seconds = time.monotonic() - started
    # Log what happened, not what was said: no message text in the server logs.
    log.info(
        "chat %s: tools=%s sources=%s ticket=%s cost=$%.5f time=%.1fs",
        chat_id, [name for name, _ in reply.tool_calls], [s["id"] for s in reply.sources],
        reply.ticket_id, reply.cost, seconds,
    )
    answer = format_reply(reply)
    if context.chat_data.get("debug"):
        answer = f"{answer}\n\n{debug_line(reply, seconds)}"[:TELEGRAM_LIMIT]
    await update.message.reply_text(answer)
    if reply.ticket_id:
        await post_ticket(context, reply.ticket_id)


# Staff, in the support chat (a channel or a group)

async def on_staff_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    post = update.effective_message
    parsed = parse_staff_command(post.text)
    if not parsed:
        return
    command, ticket_id, body = parsed
    chat = update.effective_chat
    log.info("staff command /%s %s in chat %s", command, ticket_id, chat.id)
    if command == "chatid":  # setup helper: works in any chat the bot can read
        await post.reply_text(f"This chat's ID is {chat.id}. Put SUPPORT_CHAT_ID={chat.id} "
                              "in .env and restart the bot.")
        return
    support = context.bot_data.get("support_chat")
    if not is_support_chat(chat, support):
        # Other chats can't act on tickets, but say why instead of staying silent.
        why = ("this chat isn't the one in SUPPORT_CHAT_ID" if support
               else "SUPPORT_CHAT_ID isn't set on the server")
        log.warning("ignored /%s from chat %s: %s", command, chat.id, why)
        if command in ("reply", "resolve"):
            await post.reply_text(NOT_SUPPORT_CHAT.format(why=why))
        return
    if command == "reply":
        await staff_reply(post, context, ticket_id, body)
    elif command == "resolve":
        await staff_resolve(post, context, ticket_id)
    else:
        await post.reply_text(CHANNEL_HELP)


async def staff_reply(post: Message, context: ContextTypes.DEFAULT_TYPE, ticket_id: str, body: str) -> None:
    ticket = handoffs.get_ticket(ticket_id) if ticket_id else None
    if not ticket or ticket["status"] != "open":
        await post.reply_text(f"No open ticket {ticket_id or '(missing ticket ID)'}.")
        return
    if not body:
        await post.reply_text(f"Add the message: /reply {ticket_id} <text>")
        return
    if not ticket["chat_id"].lstrip("-").isdigit():
        await post.reply_text(f"{ticket_id} came from the terminal chat; there is no Telegram customer.")
        return
    try:
        await context.bot.send_message(int(ticket["chat_id"]), STAFF_PREFIX + body)
    except TelegramError as error:
        log.warning("could not deliver a staff reply for %s: %s", ticket_id, error.message)
        await post.reply_text(f"Couldn't deliver to the customer: {error.message}")
        return
    await post.reply_text(f"Sent to the customer of {ticket_id}.")


async def staff_resolve(post: Message, context: ContextTypes.DEFAULT_TYPE, ticket_id: str) -> None:
    ticket = handoffs.resolve(ticket_id) if ticket_id else None
    if not ticket:
        await post.reply_text(f"No open ticket {ticket_id or '(missing ticket ID)'}.")
        return
    if ticket["chat_id"].lstrip("-").isdigit():
        try:
            await context.bot.send_message(int(ticket["chat_id"]), RESOLVED_NOTE.format(ticket=ticket_id))
        except TelegramError:
            log.warning("could not tell the customer that %s was closed", ticket_id)
    await post.reply_text(f"Closed {ticket_id}. The assistant answers this customer again.")


async def _announce(app: Application) -> None:
    log.info("Bot @%s is running: https://t.me/%s", app.bot.username, app.bot.username)
    support = app.bot_data.get("support_chat")
    if not support:
        return
    try:  # catch a wrong ID or missing rights at startup, not at the first handoff
        chat = await app.bot.get_chat(_chat_ref(support))
        member = await app.bot.get_chat_member(chat.id, app.bot.id)
    except TelegramError as error:
        log.error("can't open the support chat %s: %s. Is the bot in it?", support, error.message)
        return
    log.info("Support chat: %s %r (%s); the bot is %s there", chat.type, chat.title, chat.id, member.status)
    if chat.type == Chat.CHANNEL and not getattr(member, "can_post_messages", False):
        log.error("the bot can't post in the support channel: make it an admin with 'Post messages'")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)  # hide one log line per poll

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()  # .env is loaded by shop_agent.llm
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN is not set in .env")
    support = os.environ.get("SUPPORT_CHAT_ID", "").strip() or None
    if not support:
        log.warning("SUPPORT_CHAT_ID is not set: tickets are saved but not posted. "
                    "Post /chatid in your support channel to get its ID.")

    conn = connect()
    create_schema(conn)
    conn.close()

    app = Application.builder().token(token).post_init(_announce).build()
    app.bot_data["support_chat"] = support
    # Customers: new messages in private chats only. Without the chat filter, channel posts
    # would reach these handlers too; without the update filter, so would edited messages.
    private = filters.ChatType.PRIVATE & filters.UpdateType.MESSAGE
    app.add_handler(CommandHandler("start", start, filters=private))
    app.add_handler(CommandHandler("reset", reset, filters=private))
    app.add_handler(CommandHandler("orders", show_orders, filters=private))
    app.add_handler(CommandHandler("debug", toggle_debug, filters=private))
    app.add_handler(MessageHandler(private & filters.TEXT & ~filters.COMMAND, on_message))
    # Staff: posts in a channel, or messages in a group. on_staff_message checks which chat.
    staff_chats = filters.UpdateType.CHANNEL_POST | (filters.ChatType.GROUPS & filters.UpdateType.MESSAGE)
    app.add_handler(MessageHandler(staff_chats & filters.TEXT, on_staff_message))
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
