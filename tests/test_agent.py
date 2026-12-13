"""Step 3 checks for the agent's wiring, with a scripted fake model: no API calls.

The fake model replays the messages we give it, so these tests check our code
(tool loop, sources from artifacts, citations), not the model's judgment.
Judgment is what the Step 6 evals measure with a real model.
"""

import json
from datetime import date

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from shop_agent import db, handoffs, rag
from shop_agent.agent import ask, build_agent, summarize_turn
from shop_agent.seed import seed

HIT = {
    "id": 7, "doc": "returns-policy.md", "title": "Returns and refunds policy",
    "section": "Refunds", "text": "We inspect returns within 3 business days.", "score": 0.61,
}


class ScriptedModel(GenericFakeChatModel):
    """create_agent binds tools to the model; the fake doesn't need them."""

    def bind_tools(self, tools, **kwargs):
        return self


def search_call(question: str, call_id: str = "call-1") -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": "search_policies", "args": {"question": question}, "id": call_id}
    ])


def test_agent_searches_then_answers_with_its_source(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda question: [HIT])
    model = ScriptedModel(messages=iter([
        search_call("refund time"),
        AIMessage(content="We inspect returns within 3 business days [S7]."),
    ]))
    reply = ask("test-session", "How long do refunds take?", agent=build_agent(model))

    assert reply.text == "We inspect returns within 3 business days [S7]."
    assert [s["id"] for s in reply.sources] == [7]
    assert reply.tool_calls == [("search_policies", {"question": "refund time"})]
    assert reply.unverified_tags == []


def test_sources_come_from_search_results_not_from_the_model():
    messages = [
        HumanMessage("Hi"), AIMessage("Hello!"),
        HumanMessage("Refunds?"),
        search_call("refunds", "c1"),
        ToolMessage(content="[S7] ...", artifact=[HIT], name="search_policies", tool_call_id="c1"),
        AIMessage(content="Returns are inspected within 3 business days [S7]. A fee applies [S99]."),
    ]
    reply = summarize_turn(messages)
    assert [s["id"] for s in reply.sources] == [7]
    assert reply.unverified_tags == [99]  # cited, but no search returned it
    assert reply.tool_calls == [("search_policies", {"question": "refunds"})]


def test_follow_up_may_cite_a_section_found_earlier():
    messages = [
        HumanMessage("Refunds?"),
        search_call("refunds", "c1"),
        ToolMessage(content="[S7] ...", artifact=[HIT], name="search_policies", tool_call_id="c1"),
        AIMessage(content="Within 3 business days [S7]."),
        HumanMessage("And how will I get the money?"),
        AIMessage(content="It goes back to your original payment method, as in [S7]."),
    ]
    reply = summarize_turn(messages)
    assert [s["id"] for s in reply.sources] == [7]
    assert reply.tool_calls == []


def test_answer_text_from_content_blocks():
    messages = [HumanMessage("Hi"), AIMessage(content=[{"type": "text", "text": "Hello "},
                                                       {"type": "text", "text": "there"}])]
    assert summarize_turn(messages).text == "Hello there"


# Step 4: order tools, run through the real agent loop with a seeded test database.

def lookup_call(email: str, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[
        {"name": "lookup_order", "args": {"order_number": "ORD-1001", "email": email}, "id": call_id}
    ])


@pytest.fixture
def seeded_db(tmp_path, monkeypatch):
    path = tmp_path / "shop.db"
    seed(path, today=date.today())
    monkeypatch.setattr(db, "DB_PATH", path)  # the order tools look it up at call time
    return path


def test_lookup_returns_the_order_when_number_and_email_match(seeded_db):
    model = ScriptedModel(messages=iter([
        lookup_call("maya.chen@example.com", "c1"),
        AIMessage(content="Your order was delivered 5 days ago."),
    ]))
    reply = ask("s1", "Where is ORD-1001? maya.chen@example.com", agent=build_agent(model), chat_id="chat-1")
    name, result = reply.tool_results[0]
    view = json.loads(result)
    assert name == "lookup_order"
    assert view["status"] == "delivered" and view["days_since_delivery"] == 5
    assert "email" not in result


def test_three_wrong_emails_lock_the_chat(seeded_db):
    model = ScriptedModel(messages=iter([
        *[lookup_call(f"guess{n}@example.com", f"c{n}") for n in range(4)],
        AIMessage(content="I couldn't verify those details."),
    ]))
    reply = ask("s2", "ORD-1001, maybe one of my emails", agent=build_agent(model), chat_id="chat-2")
    outcomes = [result.split(":")[0] for _, result in reply.tool_results]
    assert outcomes == ["NOT_VERIFIED", "NOT_VERIFIED", "NOT_VERIFIED", "LOCKED"]


# Step 5: handoff to a person.

def handoff_call(call_id: str = "h1", **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": "handoff_to_human", "args": args, "id": call_id}])


def test_handoff_saves_a_ticket_with_the_transcript(seeded_db):
    model = ScriptedModel(messages=iter([
        handoff_call(reason="angry", issue="Customer is upset about a late parcel.", done_so_far="Nothing yet."),
        AIMessage(content="I've passed this to our team (ticket number above)."),
    ]))
    reply = ask("s3", "THIRD TIME ASKING. WHERE IS MY PACKAGE??", agent=build_agent(model), chat_id="chat-3")
    ticket = handoffs.get_ticket(reply.ticket_id)
    assert ticket["chat_id"] == "chat-3" and ticket["reason"] == "angry" and ticket["status"] == "open"
    assert json.loads(ticket["transcript"])[0] == ["customer", "THIRD TIME ASKING. WHERE IS MY PACKAGE??"]


def test_handoff_marks_an_order_verified_only_after_a_lookup(seeded_db):
    model = ScriptedModel(messages=iter([
        lookup_call("maya.chen@example.com", "c1"),
        handoff_call("h1", reason="asked_for_human", issue="Wants to talk to a person.",
                     done_so_far="Looked up ORD-1001.", order_number="ORD-1001"),
        AIMessage(content="A team member will continue here."),
    ]))
    reply = ask("s4", "ORD-1001, maya.chen@example.com. I want a person.", agent=build_agent(model), chat_id="chat-4")
    assert handoffs.get_ticket(reply.ticket_id)["order_verified"] == 1
