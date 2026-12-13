"""Build everything the agent needs: demo orders, then embedded document chunks.

Run from the project root (also used on the VPS after each update):

    python scripts/setup.py
"""

from shop_agent import rag
from shop_agent.seed import seed, write_readme

if __name__ == "__main__":
    print(f"Seeded {seed()} demo orders")
    write_readme()
    print(f"Embedded {rag.ingest()} document chunks")
