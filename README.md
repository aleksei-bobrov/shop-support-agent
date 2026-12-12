# Shop Support Agent

A LangChain agent for a fictional online shop. It answers shipping, returns and product questions from the shop's policy documents (RAG over SQLite) and shows its sources, looks up orders only after checking the order number and email, starts returns, and hands the chat to a human with a short summary when it is unsure or the customer is angry.

> Work in progress: built step by step. This README grows with each step.

## Quickstart

Requires Python 3.12+ and an [OpenRouter](https://openrouter.ai) API key.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # then fill in OPENROUTER_API_KEY and AGENT_MODEL
python scripts/smoke_test.py    # Step 0: model call, tool call, embeddings
python scripts/seed.py          # Step 1: demo orders into data/shop.db
pytest                          # consistency tests, no API calls
```

With [uv](https://docs.astral.sh/uv/) instead: `uv sync --extra dev`, then prefix the commands with `uv run`.

## Demo data

Fernhollow Outdoor is an invented outdoor-gear shop. Its three policy documents live in `data/docs/`, and [data/README.md](data/README.md) lists the demo orders, what each one is for, and the topics the documents leave out on purpose.

## Project structure

```text
data/docs/                    # shipping, returns and product documents (the RAG sources)
data/README.md                # demo orders to try, written by scripts/seed.py
src/shop_agent/llm.py         # the only module that talks to OpenRouter
src/shop_agent/db.py          # SQLite schema and connection
src/shop_agent/demo_data.py   # demo orders, one per scenario
src/shop_agent/seed.py        # rebuilds data/shop.db
scripts/                      # smoke_test.py, seed.py
tests/                        # pytest, no API calls
```

## License

MIT
