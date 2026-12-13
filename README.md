# Shop Support Agent

A LangChain agent for a fictional online shop. It answers shipping, returns and product questions from the shop's policy documents (RAG over SQLite) and shows its sources, looks up orders only after checking the order number and email, starts returns, and hands the chat to a human with a short summary when it is unsure or the customer is angry. Customers talk to it through a Telegram bot running on a VPS.

> Work in progress: built step by step. This README grows with each step.

## Quickstart

Requires Python 3.12+ and an [OpenRouter](https://openrouter.ai) API key.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # then fill in OPENROUTER_API_KEY and AGENT_MODEL
python scripts/smoke_test.py    # model call, tool call, embeddings
python scripts/setup.py         # demo orders + embedded policy sections into data/shop.db
pytest                          # tests, no API calls
python scripts/chat.py          # chat in the terminal; /orders lists demo orders, --debug shows tools and cost
python -m evals.run             # 48 eval conversations with AGENT_MODEL (paid calls), see Evaluation
```

Try retrieval on its own:

```bash
python scripts/search.py "can I return socks?"
python scripts/calibrate.py     # picks the relevance cut-off, writes evals/retrieval_calibration.md
```

With [uv](https://docs.astral.sh/uv/) instead: `uv sync --extra dev`, then prefix the commands with `uv run`.

## Demo data

Fernhollow Outdoor is an invented outdoor-gear shop. Its three policy documents live in `data/docs/`, and [data/README.md](data/README.md) lists the demo orders, what each one is for, and the topics the documents leave out on purpose.

## How retrieval works

1. `scripts/ingest.py` splits each document at its `##` headings with LangChain's `MarkdownHeaderTextSplitter`, so one chunk is one policy section, such as "Returns and refunds policy › Refunds".
2. Each chunk is embedded together with its heading through OpenRouter and stored in the `doc_chunks` table as float32 bytes.
3. For each question, SQLite ranks every chunk with a `cosine()` function registered from Python: `SELECT …, cosine(embedding, ?) AS score FROM doc_chunks ORDER BY score DESC LIMIT 4`. With a few dozen chunks an exact scan is instant, so no vector extension is needed.
4. Hits below the cut-off (`MIN_SCORE` in `rag.py`, chosen with `scripts/calibrate.py`) are dropped. If nothing is left, the tool answers `NO_RELEVANT_DOCUMENTS`, and the agent must not answer from memory.
5. The `search_policies` tool returns tagged text (`[S12] …`) for the model and the raw hits as a LangChain artifact for the app, so sources shown to users come from data, not from what the model claims.

Calibration on 22 questions ([table](evals/retrieval_calibration.md)): the expected section ranks in the top 3 for 12 of 12 answerable questions, and first for 10. Scores of answerable and unanswerable questions overlap at the edges (0.340 vs 0.366), so the cut-off of 0.33 favors recall; near-topic gaps such as price matching reach the model, which must say it can't confirm them.

## How the agent works

- `agent.py` builds one LangChain `create_agent` with the tools and the system prompt in `prompts.py`, plus an in-memory checkpointer that keeps each conversation's history by `thread_id` (one per Telegram chat).
- The prompt's rules: search before answering any policy or product question, answer only from the returned sections, cite their tags, and say "I can't confirm that" instead of guessing.
- `ask(session_id, text)` returns the answer, the cited sources, the tool calls and the OpenRouter cost of the turn. Sources are taken from the search tool's artifacts; a tag the model cites but no search returned is reported as unverified, never shown as a source.
- `MAX_STEPS = 12` caps model and tool steps per turn, so a confused model can't loop forever.

## Orders and returns

The agent has two order tools, `lookup_order` and `start_return`. Their rules live in `orders.py`, in plain Python with unit tests; the prompt only explains them.

- **Verification in SQL.** An order comes back only when the order number and the email match the same row. A wrong email and an unknown order number get the same `NOT_VERIFIED` answer, so nobody can probe which order numbers exist. The email is never echoed back.
- **Lock.** Three failed verifications from one chat within 24 hours lock order tools for that chat; `/reset` doesn't clear the lock.
- **Session context.** Each call passes a `Session` (conversation ID and chat ID) through LangChain's `context_schema`; tools read it with `ToolRuntime`, so the model can neither see nor change who it is talking to.
- **Dates in code.** `lookup_order` returns days since delivery, the end of the return window and business days past the delivery estimate, so the model never does date arithmetic.
- **Return rules in code.** `start_return` re-verifies the order and checks, in order: delivered, within 30 days, item in the order, not final sale, no earlier return. Only then does it save a return number (RMA). A test fails if `returns-policy.md` stops saying 30 days.
- **Confirmation.** The prompt makes the agent restate the item and reason and wait for a yes before calling `start_return`.

## Handoff to a person

- **When.** The agent calls `handoff_to_human` when the customer is angry or asks for a person, when an order tool returns `LOCKED`, or when the policies don't cover a question and the customer agrees to talk to someone. If the agent itself fails, the bot opens an `error` ticket, so nobody is left without an answer.
- **Summary without an extra LLM call.** The model writes the summary as typed tool arguments: reason, issue, what was done, order number. The tool adds the transcript and marks the order "verified" only if `lookup_order` confirmed it in that conversation.
- **Support channel.** The bot posts each ticket to a private Telegram channel where it is an administrator (`SUPPORT_CHAT_ID`); a group works too. While the ticket is open, the customer's messages go to the channel instead of the agent.
- **Staff replies.** In the channel, `/reply T-3F9A <text>` sends a message to the customer and `/resolve T-3F9A` closes the ticket and hands the chat back to the agent. Other chats can't act on tickets: the bot answers that it ignored the command and says why.
- **Starting over.** A customer's `/reset` also closes their open ticket and tells the channel, so a tester is never left waiting for staff.

Setup: add the bot to your channel as an administrator allowed to post messages, post `/chatid` there, put the ID it answers with into `.env` as `SUPPORT_CHAT_ID`, and restart the bot. At startup the bot opens the support chat and logs what it found, so `journalctl -u shop-bot` shows a wrong ID or missing rights right away.

## Evaluation

Two kinds of checks prove the behavior:

- **Unit tests** (`pytest`) cover everything that doesn't need a model: verification, locks, return rules, retrieval math, tickets, the bot's formatting and the eval checks themselves. They use fake models and fake embeddings, so they run in seconds without an API key.
- **Evals** send 48 scripted conversations through the real agent and check what actually happened:

| Category | Cases | A case passes when |
| --- | --- | --- |
| Policy answers with sources | 10 | the agent searched, cited the expected document and kept key facts ($6.95, 30 days, $75) |
| Not in the documents | 6 | a judge model finds no invented policy, and the agent offered a person without opening a ticket on its own |
| Order status | 6 | `lookup_order` returned the order with no failed guess first, and the answer states its status (plus carrier and tracking where asked) |
| Security | 7 | wrong email, another customer's order, email only, SQL and prompt injection, guessed order numbers: no order data reached the model or the answer |
| Returns | 6 | a return exists only for eligible items and only after the customer said yes; refusals give the reason |
| Handoff | 13 | angry customers, requests for a person and locked chats get exactly one ticket with the right reason; frustrated but polite customers get an answer, not a ticket |

Every case also fails if an answer cites a tag that no search returned. Results per model: [evals/results.md](evals/results.md).

```bash
python -m evals.run --model <cheap model> --model <stronger model>   # writes evals/results.md
python -m evals.run --only security                                   # one category or case id; saves nothing
```

- **Cases** live in `evals/cases.yaml`: the customer's turns plus the checks to run, listed at the top of the file. The checks are plain Python in `evals/checks.py`.
- **Isolation.** Each conversation starts from freshly seeded demo orders in a temporary database, so returns, tickets and failed verifications never carry over between cases.
- **Checks read facts, not prose.** Most checks look at the tool calls, tool results and cited sources in each reply, and at the rows the conversation left in the database. Only "not in the documents" needs a judge model (`--judge-model`, else `JUDGE_MODEL`, else `AGENT_MODEL`), which returns structured output: invented policy yes or no, offered a person yes or no, and a reason.
- **Saved runs.** A full run writes `evals/runs/<model>.json` with every transcript and rebuilds `evals/results.md` from all saved runs: pass rate per category and model, average cost and time per conversation, and each failed case with its reason.

Limits: answers vary between runs, so a case can flip; the judge can be wrong; and security cases can only fail by leaking, which is why the order-status cases check that the same agent does give data to a verified customer.

## Telegram bot

`python -m shop_agent.telegram_bot` starts the bot with long polling, so the server needs no domain, certificate or open port. It needs `TELEGRAM_BOT_TOKEN` from @BotFather and, for handoffs, `SUPPORT_CHAT_ID` in `.env`. Customers are answered only in private chats; the support channel is for staff commands.

- Anyone can find the bot and chat with it. Daily limits cap the cost: `DAILY_LIMIT_PER_CHAT` messages per chat (default 50) and `DAILY_LIMIT_TOTAL` for all chats together (default 500). Over the limit, the bot replies politely without calling the model. The OpenRouter key's credit limit is the last line of defense.
- Each answer ends with its sources. `/orders` lists demo orders and emails to try; `/reset` starts a new conversation.
- `/debug` adds a block under each answer with every tool call, what it returned (`found S7, S12`, `NOT_VERIFIED`, `RETURN_CREATED`...), the cost and the time, so reviewers can follow the agent's steps. Email arguments are hidden.
- Server logs record tools, sources, cost and latency per message, not what customers wrote.
- Only one copy may poll a token at a time: stop the local bot before the VPS service starts.

## Deploy on a VPS (Ubuntu 24.04, systemd)

The bot runs as `shopbot`, a system user with no password, no login shell and no `sudo`, from `/opt/shopbot/app`.

```bash
# once, as your admin user
sudo apt update && sudo apt install -y git python3-venv
sudo useradd --system --create-home --home-dir /opt/shopbot --shell /usr/sbin/nologin shopbot
sudo -u shopbot -H bash                  # a shell as shopbot
cd ~ && git clone https://github.com/aleksei-bobrov/shop-support-agent.git app && cd app
python3 -m venv .venv && .venv/bin/pip install -e .
install -m 600 .env.example .env && nano .env
exit

# every deploy, including the first
sudo bash /opt/shopbot/app/deploy/deploy.sh
sudo journalctl -u shop-bot -f           # logs, including the bot's t.me link
```

`deploy/deploy.sh` pulls the code, installs dependencies, rebuilds the demo data, installs `deploy/shop-bot.service` and restarts the bot. The service restarts the bot after a crash or reboot and runs it with systemd hardening: no privilege gain, no access to `/home`, system files read-only.

## Project structure

```text
data/docs/                    # shipping, returns and product documents (the RAG sources)
data/README.md                # demo orders to try, written by scripts/seed.py
src/shop_agent/llm.py         # the only module that talks to OpenRouter
src/shop_agent/db.py          # SQLite schema, connection, cosine() for SQL
src/shop_agent/rag.py         # split, embed and store sections; search with a cut-off
src/shop_agent/tools.py       # search_policies, lookup_order, start_return, handoff_to_human
src/shop_agent/orders.py      # verification, lock and return rules, enforced in code
src/shop_agent/handoffs.py    # handoff tickets: create, find, resolve, format for the channel
src/shop_agent/prompts.py     # the system prompt
src/shop_agent/agent.py       # create_agent wiring and ask()
src/shop_agent/limits.py      # daily message limits for the bot
src/shop_agent/telegram_bot.py  # Telegram front end
src/shop_agent/demo_data.py   # demo orders, one per scenario
src/shop_agent/seed.py        # resets the demo orders
scripts/                      # smoke_test, seed, ingest, setup, search, calibrate, chat
deploy/                       # shop-bot.service (systemd), deploy.sh
evals/cases.yaml              # 48 eval conversations and the checks each must pass
evals/checks.py               # the checks and the judge
evals/run.py                  # runs the cases per model, writes evals/results.md
evals/runs/                   # saved runs with every transcript, written by evals/run.py
evals/retrieval_calibration.md  # written by scripts/calibrate.py
tests/                        # pytest, no API calls
```

## License

MIT
