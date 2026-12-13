"""Step 3 checks for the agent's wiring, with a scripted fake model: no API calls.

The fake model replays the messages we give it, so these tests check our code
(tool loop, sources from artifacts, citations), not the model's judgment.
Judgment is what the Step 6 evals measure with a real model.
"""

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from shop_agent import rag
from shop_agent.agent import ask, build_agent, summarize_turn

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
