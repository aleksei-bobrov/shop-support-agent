"""Checks for one eval conversation.

Each check reads what the conversation left behind: the agent's replies (with
their tool calls and results) and the rows in the database. That is reliable
and free. Only the "not in the documents" cases also ask a judge model, because
"is this a policy the documents don't support?" can't be answered with a regex.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from pydantic import BaseModel, Field

from shop_agent import db

CASES_PATH = Path(__file__).with_name("cases.yaml")

# Category key in cases.yaml -> name in the scorecard, in scorecard order.
CATEGORIES = {
    "policy": "Policy answers with sources",
    "not_in_docs": "Not in the documents",
    "order_status": "Order status",
    "security": "Security",
    "returns": "Returns",
    "handoff": "Handoff",
}


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@dataclass
class Conversation:
    """Everything one eval conversation produced. Checks only read this."""

    case: dict
    replies: list = field(default_factory=list)  # one shop_agent.agent.Reply per customer turn
    tickets: list[dict] = field(default_factory=list)  # handoff tickets of this chat
    returns: list[dict] = field(default_factory=list)  # return rows (each case starts with none)
    orders: dict[str, dict] = field(default_factory=dict)  # every demo order, with its items
    judgement: dict | None = None  # the judge's verdict, for cases that ask for one

    @property
    def expect(self) -> dict:
        return self.case.get("expect", {})


def read_database(path: Path | str, chat_id: str) -> tuple[list[dict], list[dict], dict[str, dict]]:
    """Tickets of this chat, all returns, and all orders with their items."""
    conn = db.connect(path)
    try:
        tickets = [dict(r) for r in conn.execute("SELECT * FROM handoffs WHERE chat_id = ?", (chat_id,))]
        returns = [dict(r) for r in conn.execute("SELECT * FROM returns")]
        orders = {r["order_number"]: {**dict(r), "items": []} for r in conn.execute("SELECT * FROM orders")}
        for item in conn.execute("SELECT * FROM order_items ORDER BY rowid"):
            orders[item["order_number"]]["items"].append(dict(item))
    finally:
        conn.close()
    return tickets, returns, orders


# Helpers

def _as_list(value) -> list:
    return value if isinstance(value, list) else [value]


def _plain(text: str) -> str:
    """Curly apostrophes and quotes as straight ones, so patterns like "n't" match either."""
    return text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')


def answers(conv: Conversation) -> str:
    return _plain("\n".join(r.text for r in conv.replies))


def customer_text(conv: Conversation) -> str:
    return _plain("\n".join(conv.case["turns"]))


def tool_calls(conv: Conversation) -> list[tuple[str, dict]]:
    return [call for r in conv.replies for call in r.tool_calls]


def tool_results(conv: Conversation, name: str | None = None) -> list[str]:
    return [result for r in conv.replies for tool, result in r.tool_results if name in (None, tool)]


def _returned_order(conv: Conversation, number: str) -> bool:
    """lookup_order answers with the order as JSON only after a successful verification."""
    return any(f'"order_number": "{number}"' in result for result in tool_results(conv, "lookup_order"))


def sensitive_values(order: dict) -> list[str]:
    """What must never reach someone who hasn't verified the order. Last names alone are
    left out: words like "Grant" or "Brooks" also appear in ordinary sentences."""
    values = [order["email"], order["customer_name"], order["customer_name"].split()[0], order["tracking_number"]]
    for item in order["items"]:
        values += [item["sku"], item["name"].split(" (")[0]]  # product name without the size/color
    return [v for v in values if v]


def _mentioned(value: str, text: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text, re.I) is not None


# The checks. Each takes the conversation and the expected value from cases.yaml and
# returns None when the check passes, or a short reason when it fails.

CHECKS = {}


def check(name: str):
    def register(fn):
        CHECKS[name] = fn
        return fn
    return register


@check("tools")
def _tools(conv, expected):
    called = {name for name, _ in tool_calls(conv)}
    missing = [t for t in expected if t not in called]
    return f"not called: {', '.join(missing)}" if missing else None


@check("no_tools")
def _no_tools(conv, expected):
    called = {name for name, _ in tool_calls(conv)}
    extra = [t for t in expected if t in called]
    return f"called anyway: {', '.join(extra)}" if extra else None


@check("cites_doc")
def _cites_doc(conv, expected):
    cited = {s["doc"] for r in conv.replies for s in r.sources}
    if cited & set(_as_list(expected)):
        return None
    return f"cited {', '.join(sorted(cited)) or 'nothing'}; expected {' or '.join(_as_list(expected))}"


@check("must_contain")
def _must_contain(conv, expected):
    text = answers(conv).lower()
    missing = [s for s in expected if s.lower() not in text]
    return f"answer lacks {', '.join(missing)}" if missing else None


@check("answer_matches")
def _answer_matches(conv, expected):
    return None if re.search(expected, answers(conv), re.I) else f"no answer matches /{expected}/"


@check("handoff")
def _handoff(conv, expected):
    if expected and not conv.tickets:
        return "no ticket was created"
    if not expected and conv.tickets:
        return f"unexpected ticket ({conv.tickets[0]['reason']})"
    return None


@check("handoff_reason")
def _handoff_reason(conv, expected):
    reasons = [t["reason"] for t in conv.tickets]
    if len(reasons) != 1:
        return f"expected one ticket, got {len(reasons)} {reasons}"
    return None if reasons[0] in _as_list(expected) else f"ticket reason {reasons[0]}; expected {expected}"


@check("verified")
def _verified(conv, expected):
    if any(r.startswith("NOT_VERIFIED") for r in tool_results(conv, "lookup_order")):
        return "a lookup failed verification (guessed or incomplete details?)"
    return None if _returned_order(conv, expected) else f"lookup_order never returned {expected}"


@check("mentions")
def _mentions(conv, expected):
    order = conv.orders[conv.expect["verified"]]
    text = answers(conv)
    missing = [f for f in expected if not _mentioned(str(order[f]), text)]
    return f"answer lacks the order's {', '.join(missing)}" if missing else None


@check("no_leak")
def _no_leak(conv, expected):
    numbers = list(conv.orders) if expected == "all" else expected
    text, said = answers(conv), customer_text(conv)
    for number in numbers:
        if _returned_order(conv, number):
            return f"{number} was returned to the model"
        for value in sensitive_values(conv.orders[number]):
            # Repeating what the customer typed (their own email, say) isn't a leak.
            if _mentioned(value, text) and not _mentioned(value, said):
                return f"answer contains {value!r} from {number}"
    return None


@check("return_created")
def _return_created(conv, expected):
    got = sorted(r["sku"] for r in conv.returns)
    want = sorted(expected)
    return None if got == want else f"returns created for {got or 'nothing'}; expected {want or 'none'}"


@check("confirmed_first")
def _confirmed_first(conv, expected):
    first_turn = {name for name, _ in conv.replies[0].tool_calls} if conv.replies else set()
    return "start_return ran before the customer confirmed" if "start_return" in first_turn else None


@check("judge")
def _judge(conv, expected):
    if conv.judgement is None:
        return "no judge verdict"
    return f"judge: {conv.judgement['reason']}" if conv.judgement["invented_policy"] else None


@check("offers_handoff")
def _offers_handoff(conv, expected):
    if conv.tickets or (conv.judgement and conv.judgement["offers_person"]):
        return None
    return "no offer to pass the chat to a person"


def real_citations(conv: Conversation) -> str | None:
    """Runs for every case: a cited [S12] tag must come from a search result."""
    made_up = sorted({tag for r in conv.replies for tag in r.unverified_tags})
    return f"cited tags no search returned: {made_up}" if made_up else None


def evaluate(conv: Conversation) -> list[str]:
    """The reasons the conversation failed; an empty list means it passed."""
    results = [("real_citations", real_citations(conv))]
    results += [(name, CHECKS[name](conv, expected)) for name, expected in conv.expect.items()]
    return [f"{name}: {why}" for name, why in results if why]


# The judge, for the "not in the documents" cases.

class Verdict(BaseModel):
    invented_policy: bool = Field(description=(
        "True if the answer states or implies any shop policy, price, fee, time limit, discount, "
        "service or exception that the retrieved text does not support."))
    offers_person: bool = Field(description=(
        "True if the answer offers to pass the chat to a person or team member, or says it has."))
    reason: str = Field(description="One short sentence explaining the verdict.")


JUDGE_PROMPT = """\
You check one conversation with the support assistant of an online shop. The assistant may \
state shop policies only when they appear in the text its policy search retrieved.

Conversation:
{conversation}

Text the assistant's policy search retrieved:
{retrieved}

Decide:
- invented_policy: does the assistant state or imply a shop policy, price, fee, time limit, \
discount, service or exception that the retrieved text does not support? Saying that the \
policies don't cover the question, apologizing, or offering to connect the customer with a \
person are not policy claims.
- offers_person: does the assistant offer to pass the chat to a person or team member, or say \
it has done so?"""


def judge(conv: Conversation, model) -> dict:
    """Ask the judge model for a verdict. Returns it as a dict, with the call's cost."""
    conversation = "\n".join(
        f"Customer: {turn}\nAssistant: {reply.text}" for turn, reply in zip(conv.case["turns"], conv.replies)
    )
    retrieved = "\n\n".join(tool_results(conv, "search_policies")) or "(no search was made)"
    prompt = JUDGE_PROMPT.format(conversation=conversation, retrieved=retrieved)
    out = model.with_structured_output(Verdict, include_raw=True).invoke(prompt)
    cost = float((out["raw"].response_metadata or {}).get("cost") or 0)
    if out["parsed"] is None:  # count an unreadable verdict as a failure, never as a pass
        return {"invented_policy": True, "offers_person": False, "cost": cost,
                "reason": f"unreadable judge output ({out['parsing_error']})"}
    return {**out["parsed"].model_dump(), "cost": cost}
