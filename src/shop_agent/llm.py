"""The only module that knows about OpenRouter.

Everything else asks for `chat_model()` or `embeddings()`, so switching
model or provider later means changing this one file.
"""

import os

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_openrouter import ChatOpenRouter

# Read OPENROUTER_API_KEY, AGENT_MODEL and EMBED_MODEL from the project's .env file.
load_dotenv()

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _require(name: str) -> str:
    """Return an environment variable, or stop with a clear message if it is missing."""
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value


def chat_model(model: str | None = None, temperature: float = 0) -> ChatOpenRouter:
    """Chat model for the agent.

    ChatOpenRouter reads OPENROUTER_API_KEY from the environment.
    temperature=0 keeps answers as repeatable as possible, which the evals need.
    """
    _require("OPENROUTER_API_KEY")
    return ChatOpenRouter(model=model or _require("AGENT_MODEL"), temperature=temperature)


def embeddings() -> OpenAIEmbeddings:
    """Embedding model, called through OpenRouter's OpenAI-compatible endpoint."""
    return OpenAIEmbeddings(
        model=os.environ.get("EMBED_MODEL", "openai/text-embedding-3-small"),
        base_url=OPENROUTER_BASE_URL,
        api_key=_require("OPENROUTER_API_KEY"),
        # By default OpenAIEmbeddings sends token IDs instead of text, which many
        # non-OpenAI endpoints reject. False sends the raw text.
        check_embedding_ctx_length=False,
    )
