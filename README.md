# Shop Support Agent

A LangChain agent for a fictional online shop. It answers shipping, returns and product questions from the shop's policy documents (RAG over SQLite) and shows its sources, looks up orders only after checking the order number and email, starts returns, and hands the chat to a human with a short summary when it is unsure or the customer is angry.

> Work in progress: built step by step. This README grows with each step.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and an [OpenRouter](https://openrouter.ai) API key.

```bash
uv sync                         # creates .venv and installs dependencies
cp .env.example .env            # then fill in OPENROUTER_API_KEY and AGENT_MODEL
uv run python scripts/smoke_test.py
```

## Project structure

```text
src/shop_agent/llm.py     # the only module that talks to OpenRouter
scripts/smoke_test.py     # Step 0: model call, tool call, embeddings
```

## License

MIT
