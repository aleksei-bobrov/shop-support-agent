"""Step 1: rebuild data/shop.db with the demo orders and write data/README.md.

Safe to run any time; it starts from an empty database.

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
