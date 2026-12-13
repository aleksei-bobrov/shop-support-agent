"""The agent: LangChain's create_agent with the shop's tools, and ask(), which
every front end (terminal, Telegram, evals) calls."""

import re
from dataclasses import dataclass, field

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver

from shop_agent.llm import chat_model
from shop_agent.prompts import SYSTEM_PROMPT
from shop_agent.tools import Session, handoff_to_human, lookup_order, search_policies, start_return

TOOLS = [search_policies, lookup_order, start_return, handoff_to_human]
MAX_STEPS = 12  # model and tool steps per turn; stops a runaway loop
_TAG = re.compile(r"\[S(\d+)\]")
_TICKET = re.compile(r"^HANDOFF_CREATED: (T-[0-9A-F]{4})")


@dataclass
class Reply:
    text: str
    sources: list[dict] = field(default_factory=list)  # cited sections, in order of first citation
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)  # (tool name, arguments)
    cost: float = 0.0  # OpenRouter cost of this turn's model calls, in USD
    unverified_tags: list[int] = field(default_factory=list)  # cited tags no search returned
    tool_results: list[tuple[str, str]] = field(default_factory=list)  # (tool name, what it returned)
    ticket_id: str | None = None  # set when this turn handed the chat to a person


def build_agent(model=None):
    """The checkpointer keeps each conversation's history in memory, keyed by thread_id.
    It is lost on restart, which is fine for a demo. context_schema declares the
    Session that every call passes in and the tools read through ToolRuntime."""
    return create_agent(
        model=model or chat_model(),
        tools=TOOLS,
        system_prompt=SYSTEM_PROMPT,
        checkpointer=InMemorySaver(),
        context_schema=Session,
    )


_agent = None


def get_agent():
    """One agent per process, built on first use."""
    global _agent
    if _agent is None:
        _agent = build_agent()
    return _agent


def ask(session_id: str, text: str, agent=None, chat_id: str | None = None) -> Reply:
    """Send one customer message and return the answer with its sources.

    session_id keeps conversations apart (one per Telegram chat, new after /reset);
    chat_id says who is talking, for verification locks. It defaults to session_id.
    """
    agent = agent or get_agent()
    config = {"configurable": {"thread_id": session_id}, "recursion_limit": MAX_STEPS}
    result = agent.invoke(
        {"messages": [{"role": "user", "content": text}]},
        config,
        context=Session(session_id=session_id, chat_id=chat_id or session_id),
    )
    return summarize_turn(result["messages"])


def summarize_turn(messages: list[BaseMessage]) -> Reply:
    """Pull the answer, its sources, the tool calls and the cost out of the latest turn.

    Sources come from the search tool's artifacts, never from the model's words:
    a tag the model cites but no search returned is reported, not shown.
    """
    start = max(i for i, m in enumerate(messages) if isinstance(m, HumanMessage))
    turn = messages[start + 1:]

    answer = next((m for m in reversed(turn) if isinstance(m, AIMessage) and not m.tool_calls), None)
    text = _plain_text(answer.content) if answer else ""

    # Tags are stable chunk ids, so a follow-up may cite a section found in an earlier turn.
    retrieved = {}
    for m in messages:
        if isinstance(m, ToolMessage) and m.name == "search_policies":
            for hit in m.artifact or []:
                retrieved[hit["id"]] = hit

    cited = list(dict.fromkeys(int(n) for n in _TAG.findall(text)))  # unique, in order
    tool_results = [(m.name, _plain_text(m.content)) for m in turn if isinstance(m, ToolMessage)]
    tickets = [match.group(1) for name, result in tool_results
               if name == "handoff_to_human" and (match := _TICKET.match(result))]
    return Reply(
        text=text,
        sources=[retrieved[i] for i in cited if i in retrieved],
        tool_calls=[(c["name"], c["args"]) for m in turn if isinstance(m, AIMessage) for c in m.tool_calls],
        cost=sum(float(m.response_metadata.get("cost") or 0) for m in turn if isinstance(m, AIMessage)),
        unverified_tags=[i for i in cited if i not in retrieved],
        tool_results=tool_results,
        ticket_id=tickets[-1] if tickets else None,
    )


def _plain_text(content) -> str:
    """Message content is a string, or a list of content blocks for some providers."""
    if isinstance(content, str):
        return content.strip()
    return "".join(p if isinstance(p, str) else p.get("text", "") for p in content).strip()
