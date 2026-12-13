"""Chat with the agent in the terminal: the quickest way to try a change.

    python scripts/chat.py            # answers with sources
    python scripts/chat.py --debug    # also the tool calls, their results and the cost

Commands: /orders lists demo orders, /reset starts a new conversation, /quit leaves.
"""

import sys
import uuid

from shop_agent.agent import ask
from shop_agent.demo_data import demo_orders_text


def main() -> None:
    debug = "--debug" in sys.argv
    chat_id = f"cli-{uuid.uuid4().hex[:8]}"  # verification locks follow this, even across /reset
    session = chat_id
    print("Fernhollow Outdoor support. Commands: /orders, /reset, /quit.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/orders":
            print(demo_orders_text())
            continue
        if text == "/reset":
            session = f"{chat_id}-{uuid.uuid4().hex[:4]}"
            print("(new conversation)")
            continue

        reply = ask(session, text, chat_id=chat_id)
        print(f"\nbot> {reply.text}")
        for s in reply.sources:
            print(f"     [S{s['id']}] {s['title']} › {s['section']}")
        if reply.ticket_id:
            print(f"     (handed off as {reply.ticket_id}; in Telegram it goes to the support channel)")
        if debug:
            for name, args in reply.tool_calls:
                print(f"     tool: {name}({args})")
            for name, result in reply.tool_results:
                if name != "search_policies":  # search results are long; sources are shown above
                    print(f"     {name} returned: {result[:300]}")
            if reply.unverified_tags:
                print(f"     WARNING: cited tags no search returned: {reply.unverified_tags}")
            print(f"     cost: ${reply.cost:.5f}")


if __name__ == "__main__":
    main()
