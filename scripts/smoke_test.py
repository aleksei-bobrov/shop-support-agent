"""Step 0 smoke test. It proves the three things every later step relies on:

1. LangChain can call a chat model through OpenRouter.
2. That model can call a tool inside a LangChain agent.
3. Embeddings work through OpenRouter.

Run from the project root:

    uv run python scripts/smoke_test.py
"""

from langchain.agents import create_agent
from langchain_core.messages import ToolMessage

from shop_agent.llm import chat_model, embeddings


def add(a: int, b: int) -> int:
    """Add two integers and return the sum."""
    return a + b


def main() -> None:
    model = chat_model()

    print("1) Plain model call")
    reply = model.invoke("Reply with exactly: hello from OpenRouter")
    print("   model said:", reply.content)
    print("   cost (USD):", reply.response_metadata.get("cost", "not reported"))

    print("\n2) Agent with one tool")
    agent = create_agent(
        model=model,
        tools=[add],
        system_prompt="You are a calculator. Always use the add tool for arithmetic.",
    )
    result = agent.invoke({"messages": [{"role": "user", "content": "What is 2 + 40?"}]})
    for message in result["messages"]:
        calls = getattr(message, "tool_calls", None)
        detail = [(c["name"], c["args"]) for c in calls] if calls else message.content
        print(f"   {type(message).__name__:<13} {detail!r}")

    tool_used = any(isinstance(m, ToolMessage) and m.name == "add" for m in result["messages"])
    if not tool_used:
        raise SystemExit("   FAIL: the model never called the add tool. Choose a model that supports tool calling.")
    if "42" not in str(result["messages"][-1].content):
        raise SystemExit("   FAIL: the final answer does not contain 42.")
    print("   OK: the agent called add and answered 42")

    print("\n3) Embeddings")
    vector = embeddings().embed_query("Where is my order?")
    print("   vector length:", len(vector))

    print("\nAll Step 0 checks passed.")


if __name__ == "__main__":
    main()
