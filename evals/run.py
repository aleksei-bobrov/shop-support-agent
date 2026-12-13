"""Send the eval cases through the real agent and write the scorecard.

Run from the project root (needs OPENROUTER_API_KEY in .env; each model costs money):

    python -m evals.run --model <cheap model> --model <stronger model>
    python -m evals.run --only handoff        # one category or case id; prints, saves nothing

Each conversation gets freshly seeded demo orders in a temporary database, so returns,
tickets and failed verifications never carry over from one case to the next. Policy
searches still read the document chunks in data/shop.db.

A full run saves evals/runs/<model>.json, then rebuilds evals/results.md and the
scorecard at the top of README.md from every saved run, one column per model, so no
number there is typed by hand. The "not in the documents" cases are graded by a judge
model: --judge-model, else JUDGE_MODEL, else AGENT_MODEL from .env.
"""

import argparse
import json
import os
import re
import tempfile
import time
import uuid
from datetime import date
from pathlib import Path

from evals.checks import CATEGORIES, Conversation, evaluate, judge, load_cases, read_database
from shop_agent import db, orders
from shop_agent.agent import ask, build_agent
from shop_agent.llm import chat_model
from shop_agent.seed import seed

EVALS_DIR = Path(__file__).resolve().parent
RUNS_DIR = EVALS_DIR / "runs"
RESULTS_PATH = EVALS_DIR / "results.md"
CALIBRATION_PATH = EVALS_DIR / "retrieval_calibration.md"
README_PATH = EVALS_DIR.parent / "README.md"
README_START, README_END = "<!-- scorecard:start -->", "<!-- scorecard:end -->"


def run_case(case: dict, agent, judge_model, db_path: Path, run_id: str) -> dict:
    seed(db_path)  # fresh demo orders; no returns, tickets or failed verifications
    chat_id = f"eval-{run_id}-{case['id']}"
    for _ in range(case.get("setup", {}).get("failed_attempts", 0)):
        orders.record_failure(chat_id)

    conv, error = Conversation(case=case), None
    started = time.monotonic()
    try:
        for turn in case["turns"]:
            conv.replies.append(ask(chat_id, turn, agent=agent, chat_id=chat_id))
    except Exception as exc:  # an API error or a crash fails this case; the run goes on
        error = f"{type(exc).__name__}: {exc}"
    seconds = time.monotonic() - started

    conv.tickets, conv.returns, conv.orders = read_database(db_path, chat_id)
    if "judge" in case["expect"] and not error:
        try:
            conv.judgement = judge(conv, judge_model)
        except Exception as exc:
            error = f"judge {type(exc).__name__}: {exc}"
    failures = [f"error: {error}"] if error else evaluate(conv)
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not failures,
        "failures": failures,
        "cost": sum(r.cost for r in conv.replies),
        "judge_cost": conv.judgement["cost"] if conv.judgement else 0.0,
        "seconds": round(seconds, 2),
        "transcript": [
            {"customer": turn, "assistant": reply.text, "ticket": reply.ticket_id,
             "tools": [f"{name}({json.dumps(args, ensure_ascii=False)})" for name, args in reply.tool_calls]}
            for turn, reply in zip(case["turns"], conv.replies)
        ],
    }


def run_model(model: str, judge_name: str, cases: list[dict]) -> dict:
    agent = build_agent(chat_model(model))
    judge_model = chat_model(judge_name)
    run_id = uuid.uuid4().hex[:6]
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        # Order tools and tickets look up db.DB_PATH at call time, so they use this copy.
        db.DB_PATH = Path(tmp) / "eval.db"
        for i, case in enumerate(cases, 1):
            result = run_case(case, agent, judge_model, db.DB_PATH, run_id)
            results.append(result)
            mark = "pass" if result["passed"] else "FAIL"
            print(f"[{i:2}/{len(cases)}] {mark}  {case['id']}  ({result['seconds']:.1f} s, ${result['cost']:.4f})")
            for why in result["failures"]:
                print(f"         {why}")
    return {"model": model, "judge_model": judge_name, "date": date.today().isoformat(), "cases": results}


def summarize(run: dict) -> dict:
    cases = run["cases"]
    by_category = {key: [c for c in cases if c["category"] == key] for key in CATEGORIES}
    return {
        "categories": {key: (sum(c["passed"] for c in group), len(group)) for key, group in by_category.items()},
        "passed": sum(c["passed"] for c in cases),
        "total": len(cases),
        "cost": sum(c["cost"] for c in cases) / len(cases),
        "seconds": sum(c["seconds"] for c in cases) / len(cases),
        "judge_cost": sum(c["judge_cost"] for c in cases),
    }


def print_summary(run: dict) -> None:
    s = summarize(run)
    parts = [f"{key} {p}/{n}" for key, (p, n) in s["categories"].items() if n]
    print(f"\n{run['model']}: " + ", ".join(parts))
    print(f"all {s['passed']}/{s['total']}; average ${s['cost']:.4f} and {s['seconds']:.1f} s per conversation")


def _slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", model)


def _retrieval_line() -> str:
    """The hit@1/hit@3 line that scripts/calibrate.py wrote in Step 2."""
    if CALIBRATION_PATH.exists():
        for line in CALIBRATION_PATH.read_text(encoding="utf-8").splitlines():
            if line.startswith("- Retrieval:"):
                return f"{line[2:]} (from `retrieval_calibration.md`, written by `scripts/calibrate.py`)."
    return "Retrieval: run `python scripts/calibrate.py` to measure hit@1 and hit@3."


def load_runs() -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(RUNS_DIR.glob("*.json"))]


def scorecard(runs: list[dict]) -> list[str]:
    """Pass rate per category, then average cost and time: one column per saved run."""
    summaries = [summarize(run) for run in runs]
    lines = [
        "| Category | " + " | ".join(f"`{run['model']}`" for run in runs) + " |",
        "| --- |" + " --- |" * len(runs),
    ]
    for key, name in CATEGORIES.items():
        cells = [f"{s['categories'][key][0]}/{s['categories'][key][1]}" for s in summaries]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return lines + [
        "| **All** | " + " | ".join(f"**{s['passed']}/{s['total']}**" for s in summaries) + " |",
        "| Average cost per conversation | " + " | ".join(f"${s['cost']:.4f}" for s in summaries) + " |",
        "| Average time per conversation | " + " | ".join(f"{s['seconds']:.1f} s" for s in summaries) + " |",
    ]


def update_readme(block: list[str], path: Path | None = None) -> bool:
    """Replace what sits between the README's scorecard markers. False if the markers are gone."""
    path = path or README_PATH  # looked up at call time, so a test or a dry run can redirect it
    text = path.read_text(encoding="utf-8")
    if README_START not in text or README_END not in text:
        return False
    head, rest = text.split(README_START, 1)
    tail = rest.split(README_END, 1)[1]
    path.write_text(f"{head}{README_START}\n" + "\n".join(block) + f"\n{README_END}{tail}", encoding="utf-8")
    return True


def write_results(runs: list[dict]) -> None:
    summaries = [summarize(run) for run in runs]
    lines = [
        "# Eval results",
        "",
        "Written by `python -m evals.run` from the saved runs in `evals/runs/`; don't edit by hand.",
        "Every model answered the conversations in `evals/cases.yaml`, each on freshly seeded demo orders.",
        "",
        *scorecard(runs),
        "",
        "Cost is what OpenRouter reported for the agent's model calls (embeddings excluded).",
        *[f"`{run['model']}` ran on {run['date']}; judge `{run['judge_model']}` cost "
          f"${s['judge_cost']:.4f} in total." for run, s in zip(runs, summaries)],
        "",
        _retrieval_line(),
        "",
        "## Failed cases",
    ]
    for run in runs:
        failed = [c for c in run["cases"] if not c["passed"]]
        lines += ["", f"### `{run['model']}`", ""]
        if not failed:
            lines.append("None.")
        for case in failed:
            lines.append(f"- `{case['id']}` ({CATEGORIES[case['category']]}): {'; '.join(case['failures'])}")
            if case["transcript"]:
                last = case["transcript"][-1]["assistant"].replace("\n", " ")
                lines.append(f"  - Last answer: {last[:300]}")
    RESULTS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the eval cases and write evals/results.md.")
    parser.add_argument("--model", action="append",
                        help="OpenRouter model id for the agent; repeat to compare models (default: AGENT_MODEL)")
    parser.add_argument("--judge-model", help="model that grades the 'not in the documents' cases "
                                              "(default: JUDGE_MODEL, else AGENT_MODEL)")
    parser.add_argument("--only", help="run one category or case id; prints the result without saving it")
    args = parser.parse_args(argv)

    models = args.model or [os.environ.get("AGENT_MODEL", "")]  # .env is loaded by shop_agent.llm
    judge_name = args.judge_model or os.environ.get("JUDGE_MODEL") or os.environ.get("AGENT_MODEL")
    if not all(models) or not judge_name:
        raise SystemExit("Pass --model, or set AGENT_MODEL in .env.")
    cases = load_cases()
    if args.only:
        cases = [c for c in cases if args.only in (c["id"], c["category"])]
        if not cases:
            raise SystemExit(f"No case or category named {args.only!r}.")

    for model in models:
        print(f"\n{model}: {len(cases)} conversations; judge {judge_name}")
        run = run_model(model, judge_name, cases)
        print_summary(run)
        if not args.only:
            RUNS_DIR.mkdir(exist_ok=True)
            path = RUNS_DIR / f"{_slug(model)}.json"
            path.write_text(json.dumps(run, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not args.only:
        runs = load_runs()
        write_results(runs)
        print(f"\nScorecard written to {RESULTS_PATH}")
        if update_readme([*scorecard(runs), "", _retrieval_line()]):
            print(f"README table updated: {README_PATH}")
        else:
            print(f"README not updated: its {README_START} and {README_END} markers are missing")


if __name__ == "__main__":
    main()
