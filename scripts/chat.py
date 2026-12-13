"""Chat with the agent in the terminal: the quickest way to try a change.

    python scripts/chat.py            # answers with sources
    python scripts/chat.py --debug    # also the tool calls and the cost of each turn

Type /reset for a new conversation and /quit to leave.
"""

import sys
import uuid

from shop_agent.agent import ask


def main() -> None:
    debug = "--debug" in sys.argv
    session = f"cli-{uuid.uuid4().hex[:8]}"
    print("Fernhollow Outdoor support. Type /reset for a new conversation, /quit to leave.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/reset":
            session = f"cli-{uuid.uuid4().hex[:8]}"
            print("(new conversation)")
            continue

        reply = ask(session, text)
        print(f"\nbot> {reply.text}")
        for s in reply.sources:
            print(f"     [S{s['id']}] {s['title']} › {s['section']}")
        if debug:
            for name, args in reply.tool_calls:
                print(f"     tool: {name}({args})")
            if reply.unverified_tags:
                print(f"     WARNING: cited tags no search returned: {reply.unverified_tags}")
            print(f"     cost: ${reply.cost:.5f}")


if __name__ == "__main__":
    main()
