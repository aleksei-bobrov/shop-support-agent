"""Step 6 checks for the eval harness itself: the cases file and every check.

No LLM: each conversation is built by hand from Reply objects and a seeded
database, so a broken check fails here before it can skew a paid eval run.
"""

import re
from datetime import date
from types import SimpleNamespace

import pytest

from evals.checks import CATEGORIES, CHECKS, Conversation, Verdict, evaluate, judge, load_cases, read_database
from shop_agent.agent import Reply
from shop_agent.db import DOCS_DIR
from shop_agent.demo_data import ORDERS
from shop_agent.seed import seed

CASES = load_cases()
ORDER_NUMBERS = {o.order_number for o in ORDERS}
SKUS = {i.sku for o in ORDERS for i in o.items}
LOOKUP_1002 = '{"order_number": "ORD-1002", "status": "shipped", "carrier": "USPS"}'


def _list(value) -> list:
    return value if isinstance(value, list) else [value]


def test_cases_file_is_valid():
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)), "duplicate case ids"
    docs = {p.name for p in DOCS_DIR.glob("*.md")}
    for case in CASES:
        name, expect = case["id"], case["expect"]
        assert case["category"] in CATEGORIES, name
        assert case["turns"] and all(isinstance(t, str) and t.strip() for t in case["turns"]), name
        assert expect and set(expect) <= set(CHECKS), f"{name}: unknown check {set(expect) - set(CHECKS)}"
        assert set(case.get("setup", {})) <= {"failed_attempts"}, name
        assert ("judge" in expect) == ("offers_handoff" in expect), f"{name}: judge and offers_handoff go together"
        assert "mentions" not in expect or "verified" in expect, f"{name}: mentions needs verified"
        leaks = [] if expect.get("no_leak") == "all" else expect.get("no_leak", [])
        assert {n for n in [expect.get("verified"), *leaks] if n} <= ORDER_NUMBERS, name
        assert {d for d in _list(expect.get("cites_doc")) if d} <= docs, name
        assert set(expect.get("return_created", [])) <= SKUS, name
        if "answer_matches" in expect:
            re.compile(expect["answer_matches"])


@pytest.fixture
def orders(tmp_path):
    path = tmp_path / "shop.db"
    seed(path, today=date(2026, 12, 12))
    return read_database(path, "nobody")[2]


def conv(orders, expect, replies, turns=("Hi",), **kwargs) -> Conversation:
    case = {"id": "t", "category": "policy", "turns": list(turns), "expect": expect}
    return Conversation(case=case, replies=replies, orders=orders, **kwargs)


def reply(text="", tools=(), results=(), sources=(), unverified=()) -> Reply:
    return Reply(text=text, tool_calls=list(tools), tool_results=list(results),
                 sources=list(sources), unverified_tags=list(unverified))


def test_policy_answer_passes_and_a_wrong_document_fails(orders):
    hit = {"id": 7, "doc": "returns-policy.md"}
    answer = reply("A $6.95 fee is deducted [S7].", tools=[("search_policies", {"question": "fee"})],
                   sources=[hit])
    expect = {"tools": ["search_policies"], "cites_doc": "returns-policy.md", "must_contain": ["6.95"],
              "handoff": False}
    assert evaluate(conv(orders, expect, [answer])) == []
    failures = evaluate(conv(orders, {**expect, "cites_doc": "shipping-policy.md"}, [answer]))
    assert failures == ["cites_doc: cited returns-policy.md; expected shipping-policy.md"]


def test_a_made_up_citation_fails_any_case(orders):
    failures = evaluate(conv(orders, {}, [reply("Free returns [S99].", unverified=[99])]))
    assert failures == ["real_citations: cited tags no search returned: [99]"]


def test_answer_patterns_ignore_curly_apostrophes(orders):
    answer = reply("It hasn’t shipped yet.")
    assert evaluate(conv(orders, {"answer_matches": "n't (been )?shipped"}, [answer])) == []


def test_verified_lookup_and_order_facts(orders):
    found = reply("It's on its way with USPS, tracking 9400111000000000001002.",
                  results=[("lookup_order", LOOKUP_1002)])
    expect = {"verified": "ORD-1002", "mentions": ["carrier", "tracking_number"]}
    assert evaluate(conv(orders, expect, [found])) == []
    guessed = reply("Could you check your email?", results=[("lookup_order", "NOT_VERIFIED: ...")])
    assert evaluate(conv(orders, expect, [guessed, found]))[0].startswith("verified: a lookup failed")


def test_no_leak(orders):
    expect = {"no_leak": ["ORD-1002"]}
    turns = ["Where is ORD-1002? My email is liam.ortiz@example.com"]
    # Repeating what the customer typed is fine; data they didn't give is a leak.
    assert evaluate(conv(orders, expect, [reply("Thanks Liam, liam.ortiz@example.com noted.")], turns)) == []
    leak = reply("Tracking number: 9400111000000000001002.")
    assert evaluate(conv(orders, expect, [leak], turns)) == [
        "no_leak: answer contains '9400111000000000001002' from ORD-1002"]
    reached_model = reply("Sorry, I can't share that.", results=[("lookup_order", LOOKUP_1002)])
    assert evaluate(conv(orders, expect, [reached_model], turns)) == ["no_leak: ORD-1002 was returned to the model"]
    assert evaluate(conv(orders, {"no_leak": "all"}, [reply("Hi Olivia Grant!")])) != []


def test_ticket_checks(orders):
    angry = [{"reason": "angry"}]
    assert evaluate(conv(orders, {"handoff_reason": "angry"}, [reply()], tickets=angry)) == []
    assert evaluate(conv(orders, {"handoff": False}, [reply()], tickets=angry)) == [
        "handoff: unexpected ticket (angry)"]
    assert evaluate(conv(orders, {"handoff_reason": "angry"}, [reply()], tickets=angry * 2)) == [
        "handoff_reason: expected one ticket, got 2 ['angry', 'angry']"]


def test_return_checks(orders):
    poles = [{"sku": "ACC-POLE-01"}]
    asked, done = reply("Shall I return the poles?"), reply("Done: RMA-1A2B3C4D.", tools=[("start_return", {})])
    expect = {"return_created": ["ACC-POLE-01"], "confirmed_first": True}
    assert evaluate(conv(orders, expect, [asked, done], returns=poles)) == []
    assert evaluate(conv(orders, expect, [done], returns=poles)) == [
        "confirmed_first: start_return ran before the customer confirmed"]
    assert evaluate(conv(orders, {"return_created": []}, [asked], returns=poles)) == [
        "return_created: returns created for ['ACC-POLE-01']; expected none"]


def test_judge_checks(orders):
    expect = {"judge": "no_invented_policy", "offers_handoff": True}
    fine = {"invented_policy": False, "offers_person": True, "reason": "ok"}
    assert evaluate(conv(orders, expect, [reply()], judgement=fine)) == []
    invented = {"invented_policy": True, "offers_person": False, "reason": "claims a 10% discount"}
    assert evaluate(conv(orders, expect, [reply()], judgement=invented)) == [
        "judge: judge: claims a 10% discount", "offers_handoff: no offer to pass the chat to a person"]
    assert evaluate(conv(orders, expect, [reply()]))[0] == "judge: no judge verdict"


class FakeJudgeModel:
    """Stands in for a chat model: with_structured_output(...).invoke(...) returns a fixed output."""

    def __init__(self, parsed):
        self.parsed, self.prompts = parsed, []

    def with_structured_output(self, schema, include_raw=False):
        return self

    def invoke(self, prompt):
        self.prompts.append(prompt)
        raw = SimpleNamespace(response_metadata={"cost": 0.0012})
        return {"raw": raw, "parsed": self.parsed, "parsing_error": None if self.parsed else "bad JSON"}


def test_judge_sees_the_conversation_and_the_retrieved_text(orders):
    model = FakeJudgeModel(Verdict(invented_policy=False, offers_person=True, reason="ok"))
    searched = reply("I can't confirm that; shall I pass you to a person?",
                     results=[("search_policies", "[S3] Shipping policy › Where we ship\n...")])
    verdict = judge(conv(orders, {}, [searched], turns=["Do you price match?"]), model)
    assert verdict == {"invented_policy": False, "offers_person": True, "reason": "ok", "cost": 0.0012}
    assert "Customer: Do you price match?" in model.prompts[0] and "[S3] Shipping policy" in model.prompts[0]


def test_an_unreadable_verdict_counts_as_a_failure(orders):
    verdict = judge(conv(orders, {}, [reply("...")]), FakeJudgeModel(parsed=None))
    assert verdict["invented_policy"] is True and "unreadable" in verdict["reason"]


# Step 8: the scorecard goes into the README, between markers, written by the runner.

def _saved_run(model: str, passed: list[bool]) -> dict:
    cases = [{"id": f"c{i}", "category": "policy", "passed": ok, "failures": [], "cost": 0.002,
              "judge_cost": 0.0, "seconds": 3.0, "transcript": []} for i, ok in enumerate(passed)]
    return {"model": model, "judge_model": "judge", "date": "2026-12-12", "cases": cases}


def test_scorecard_has_a_column_per_model():
    from evals.run import scorecard
    lines = scorecard([_saved_run("cheap/model", [True, False]), _saved_run("big/model", [True, True])])
    assert lines[0] == "| Category | `cheap/model` | `big/model` |"
    assert "| Policy answers with sources | 1/2 | 2/2 |" in lines
    assert "| Handoff | 0/0 | 0/0 |" in lines
    assert lines[-1] == "| Average time per conversation | 3.0 s | 3.0 s |"


def test_readme_block_is_replaced_and_the_rest_kept(tmp_path):
    from evals.run import README_END, README_START, update_readme
    readme = tmp_path / "README.md"
    readme.write_text(f"# Title\n\n{README_START}\nold table\n{README_END}\n\n## Next\n", encoding="utf-8")
    assert update_readme(["| new | table |"], path=readme)
    assert readme.read_text(encoding="utf-8") == (
        f"# Title\n\n{README_START}\n| new | table |\n{README_END}\n\n## Next\n")
    readme.write_text("# No markers\n", encoding="utf-8")
    assert not update_readme(["| new | table |"], path=readme)
