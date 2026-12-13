"""Try retrieval by hand and see the scores.

    python scripts/search.py "can I return socks?"

Shows the five best sections and marks those below the relevance cut-off,
which the agent would never see.
"""

import sys

from shop_agent import rag


def main() -> None:
    question = " ".join(sys.argv[1:]) or "How long do refunds take?"
    print(f"Q: {question}   (cut-off {rag.MIN_SCORE})")
    for hit in rag.search(question, k=5, min_score=-1.0):
        flag = "" if hit["score"] >= rag.MIN_SCORE else "   <- below cut-off"
        print(f"  {hit['score']:.3f}  [S{hit['id']}] {hit['title']} › {hit['section']}{flag}")


if __name__ == "__main__":
    main()
