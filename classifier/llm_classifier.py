"""The big-model side: an OpenRouter model asked for one type, with structured output.

No training: the model gets the seven type definitions in its prompt and must answer
with one of them, enforced by a schema rather than by asking nicely.
"""

import time
from typing import Literal

from pydantic import BaseModel, Field

from classifier.labels import LABEL_NAMES, LABELS
from shop_agent.llm import chat_model


class Classification(BaseModel):
    label: Literal[tuple(LABEL_NAMES)] = Field(description="The message's type.")


PROMPT = """\
Classify one customer message sent to the support chat of Fernhollow Outdoor, an online \
outdoor-gear shop. Pick exactly one type:

{types}

If the message mixes several, pick what the customer most wants handled.

Message: {text}"""

TYPES = "\n".join(f"- {name}: {meaning}" for name, meaning in LABELS.items())


def make_classifier(model_name: str):
    """Returns classify(text) -> (label, cost in dollars, seconds). A failed call returns
    the label "error", which the comparison counts as a wrong answer."""
    model = chat_model(model_name).with_structured_output(Classification, include_raw=True)

    def classify(text: str) -> tuple[str, float, float]:
        started = time.perf_counter()
        try:
            out = model.invoke(PROMPT.format(types=TYPES, text=text))
        except Exception:
            return "error", 0.0, time.perf_counter() - started
        seconds = time.perf_counter() - started
        cost = float((out["raw"].response_metadata or {}).get("cost") or 0)
        return (out["parsed"].label if out["parsed"] else "error"), cost, seconds

    return classify
