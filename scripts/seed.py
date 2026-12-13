"""Step 1: reset the demo orders in data/shop.db and write data/README.md.

Safe to run any time: it resets orders, returns, tickets and verification
failures, and keeps the document chunks from Step 2.

Run from the project root:

    python scripts/seed.py
"""

from shop_agent.db import DB_PATH
from shop_agent.seed import README_PATH, seed, write_readme

if __name__ == "__main__":
    count = seed()
    write_readme()
    print(f"Wrote {count} demo orders to {DB_PATH}")
    print(f"Wrote the tester table to {README_PATH}")
