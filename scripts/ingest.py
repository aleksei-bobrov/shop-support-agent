"""Step 2: split the policy documents into sections, embed each one and store it
in data/shop.db. Re-run after any edit in data/docs/.

Needs OPENROUTER_API_KEY. It embeds a few dozen short sections in one request.

Run from the project root:

    python scripts/ingest.py
"""

from shop_agent import rag
from shop_agent.db import connect

if __name__ == "__main__":
    count = rag.ingest()
    conn = connect()
    try:
        for row in conn.execute("SELECT doc, COUNT(*) AS n FROM doc_chunks GROUP BY doc ORDER BY doc"):
            print(f"  {row['doc']}: {row['n']} sections")
        model = conn.execute("SELECT embed_model FROM doc_chunks LIMIT 1").fetchone()[0]
    finally:
        conn.close()
    print(f"Stored {count} chunks, embedded with {model}")
