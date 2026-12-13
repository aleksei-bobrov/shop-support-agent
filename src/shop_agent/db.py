"""SQLite access. One database file holds orders, returns, handoff tickets
and, from Step 2 on, the policy-document chunks used for RAG."""

import os
import sqlite3
from pathlib import Path

import numpy as np

# src/shop_agent/db.py -> parents[2] is the project root, wherever it is cloned.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
DB_PATH = Path(os.environ.get("SHOP_DB_PATH", PROJECT_ROOT / "data" / "shop.db"))

SCHEMA = """
CREATE TABLE IF NOT EXISTS orders (
    order_number       TEXT PRIMARY KEY,          -- 'ORD-1001'
    email              TEXT NOT NULL,             -- stored lower-case
    customer_name      TEXT NOT NULL,
    status             TEXT NOT NULL
                       CHECK (status IN ('processing', 'shipped', 'delivered', 'cancelled')),
    shipping_method    TEXT NOT NULL CHECK (shipping_method IN ('standard', 'express')),
    carrier            TEXT,
    tracking_number    TEXT,
    ordered_at         TEXT NOT NULL,             -- ISO dates: '2026-12-01'
    shipped_at         TEXT,
    estimated_delivery TEXT,
    delivered_at       TEXT,
    last_scan          TEXT,                      -- latest carrier event, in words
    last_scan_at       TEXT
);

CREATE TABLE IF NOT EXISTS order_items (
    order_number TEXT NOT NULL REFERENCES orders (order_number),
    sku          TEXT NOT NULL,
    name         TEXT NOT NULL,
    qty          INTEGER NOT NULL CHECK (qty > 0),
    price_cents  INTEGER NOT NULL CHECK (price_cents >= 0),
    final_sale   INTEGER NOT NULL DEFAULT 0 CHECK (final_sale IN (0, 1)),
    PRIMARY KEY (order_number, sku)
);

CREATE TABLE IF NOT EXISTS returns (
    rma          TEXT PRIMARY KEY,                -- 'RMA-7F3A21C9'
    order_number TEXT NOT NULL REFERENCES orders (order_number),
    sku          TEXT NOT NULL,
    reason       TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'requested',
    created_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS handoffs (
    ticket_id      TEXT PRIMARY KEY,              -- 'T-3F9A'
    chat_id        TEXT NOT NULL,                 -- customer's chat, where staff replies go
    session_id     TEXT NOT NULL,                 -- the conversation that was handed off
    reason         TEXT NOT NULL,                 -- angry | asked_for_human | not_in_docs | ...
    category       TEXT,                          -- Step 7 classifier label
    order_number   TEXT,
    order_verified INTEGER NOT NULL DEFAULT 0,    -- 1 if lookup_order confirmed it in this chat
    issue          TEXT NOT NULL,
    done_so_far    TEXT,
    transcript     TEXT NOT NULL,                 -- JSON list of [speaker, text]
    status         TEXT NOT NULL DEFAULT 'open',  -- open | resolved
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS verification_failures (
    chat_id   TEXT NOT NULL,                      -- who failed; /reset doesn't clear it
    failed_at TEXT NOT NULL                       -- UTC timestamp
);

CREATE TABLE IF NOT EXISTS daily_usage (
    day     TEXT NOT NULL,                        -- '2026-12-12'
    chat_id TEXT NOT NULL,                        -- Telegram chat ID
    count   INTEGER NOT NULL,                     -- messages answered that day
    PRIMARY KEY (day, chat_id)
);

CREATE TABLE IF NOT EXISTS doc_chunks (
    id          INTEGER PRIMARY KEY,              -- shown to the model as [S<id>]
    doc         TEXT NOT NULL,                    -- 'returns-policy.md'
    title       TEXT NOT NULL,                    -- 'Returns and refunds policy'
    section     TEXT NOT NULL,                    -- 'Refunds'
    text        TEXT NOT NULL,                    -- the section's text, without its heading
    embedding   BLOB NOT NULL,                    -- float32 vector of "title › section\\ntext"
    embed_model TEXT NOT NULL                     -- model that made the vector
);
"""


def to_blob(vector) -> bytes:
    """Store an embedding as raw float32 bytes (4 bytes per number)."""
    return np.asarray(vector, dtype=np.float32).tobytes()


def _cosine(a: bytes, b: bytes) -> float:
    """Cosine similarity of two stored vectors: 1 = same direction, 0 = unrelated."""
    x = np.frombuffer(a, dtype=np.float32)
    y = np.frombuffer(b, dtype=np.float32)
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    return float(x @ y) / denominator if denominator else 0.0


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Open the database. Rows behave like dicts: row["email"].

    Registers cosine() so SQL can rank document chunks:
        SELECT ..., cosine(embedding, ?) AS score FROM doc_chunks ORDER BY score DESC

    Open a new connection per call (per tool call later on): SQLite
    connections should not be shared between threads.
    """
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.create_function("cosine", 2, _cosine, deterministic=True)
    return conn


def create_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
