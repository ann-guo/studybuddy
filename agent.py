"""
step 9: a self-correcting agent (LangGraph)

the plain pipeline (answer.py) searches once and answers with whatever it found.
when the search misses, the best it can do is decline. this agent checks its own
answer and, if the check fails, rewrites the search query and tries again:

    expand -> retrieve -> draft -> verify --pass--> answer
                ^                    |
                |                 fail, tries left
                +---- rewrite <------+
                                     |
                                  fail, no tries left -> decline

verify is not another LLM call. it uses checks.py, which is plain code:
  - the model declined ("I couldn't find this...")        -> the search probably missed
  - it cites a page it was never shown                     -> invented citation
  - a quote isn't word for word on the page it cites       -> made up or misattributed
  - no citations or no quotes at all                       -> can't be checked
each retry puts its new pages FIRST and fills the rest (up to MAX_PAGES) with the ones
already found. so the model always reads what the latest search found, but the oldest
pages can drop out.

run:
    python agent.py "what is a DFA"
    python agent.py "what is a DFA" --max-retries 0     # behaves like the plain pipeline
"""

import argparse
import json
import operator
import time
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from answer import PAGE_OFFSET, expand_query, generate_answer, group_by_page, search_queries
from checks import DECLINE, citation_report
from llm import generate

MAX_RETRIES = 2      # extra searches after the first one
CHUNKS_PER_SEARCH = 4
MAX_PAGES = 6        # pages the model may see in total, across all searches

REWRITE_PROMPT = """A student asked a question about a textbook.
Searching the textbook didn't find a good answer.

Question: {question}
Searches already tried: {tried}
What went wrong: {problem}

Write ONE new search query that is likely to find the right textbook page. Use different
words from the searches already tried: the formal term, a synonym, or the name of the
theorem, definition or example. Reply with the search query only, on one line."""


class State(TypedDict, total=False):
    question: str
    queries: list           # every search query used so far
    pages: list             # pages found so far (answer.group_by_page format)
    answer: str
    citations: list
    report: dict            # citation report from checks.py
    problem: str            # why verify failed ("" if it passed)
    attempt: int            # 1 = first search
    status: str             # "answered" or "declined", set at the end
    steps: Annotated[list, operator.add]   # a log of what happened, for the UI and API


def build_graph(retriever, max_retries=MAX_RETRIES, offset=PAGE_OFFSET, mode="hybrid"):
    """Returns a compiled LangGraph app. Each node is a plain function: state in, changes out."""

    def expand(state):
        question = state["question"]
        expanded = expand_query(question)
        if expanded.strip().lower() == question.strip().lower():
            query = question
        else:
            query = search_queries([question, expanded], "glued")[0]   # best setup in the eval
        return {"queries": [query], "attempt": 1,
                "steps": [{"step": "expand", "query": query}]}

    def retrieve(state):
        query = state["queries"][-1]
        results = retriever.search_many([query], k=CHUNKS_PER_SEARCH, mode=mode)
        found = group_by_page(results, offset)
        pages = list(state.get("pages", []))
        known = {p["pdf_page"] for p in pages}
        new = [p for p in found if p["pdf_page"] not in known]
        pages = (new + pages)[:MAX_PAGES]      # new first, or a full list would cut them off
        return {"pages": pages,
                "steps": [{"step": "retrieve", "query": query,
                           "new_pages": [p["printed_page"] for p in new],
                           "all_pages": [p["printed_page"] for p in pages]}]}

    def draft(state):
        reply, citations = generate_answer(state["question"], state["pages"], structured=True)
        # The draft's text isn't put in the step log: it hasn't been verified yet, and
        # the stream shouldn't show an answer that verify might reject.
        return {"answer": reply, "citations": citations,
                "steps": [{"step": "draft", "attempt": state["attempt"],
                           "pages_used": len(state["pages"])}]}

    def verify(state):
        report = citation_report(state["answer"], state["citations"], state["pages"])
        problem = ""
        if report["declined"]:
            problem = "the pages found didn't contain the answer"
        elif report["invented_pages"]:
            problem = f"it cited pages that weren't found: {report['invented_pages']}"
        elif not report["cited_pages"]:
            problem = "the answer had no page citations"
        elif not report["quotes_checked"]:      # 0 of 0 quotes is not a pass
            problem = "the answer had no quotes to check"
        elif report["quotes_verified"] < report["quotes_checked"]:
            bad = [c["page"] for c in report["citations"] if not c["verified"]]
            problem = f"quotes for pages {bad} aren't on those pages"
        return {"report": report, "problem": problem,
                "steps": [{"step": "verify", "passed": not problem, "problem": problem,
                           "quotes_verified": report["quotes_verified"],
                           "quotes_checked": report["quotes_checked"]}]}

    def rewrite(state):
        reply = generate(REWRITE_PROMPT.format(
            question=state["question"],
            tried="; ".join(f'"{q}"' for q in state["queries"]),
            problem=state["problem"]), temperature=0.3)
        lines = reply.strip().splitlines()
        query = lines[0].strip().strip('"') if lines else ""
        if not query or query.lower() in {q.lower() for q in state["queries"]}:
            query = state["question"]          # nothing new: fall back to the raw question
        return {"queries": state["queries"] + [query], "attempt": state["attempt"] + 1,
                "steps": [{"step": "rewrite", "query": query, "because": state["problem"]}]}

    def finish(state):
        return {"status": "answered", "steps": [{"step": "done", "status": "answered"}]}

    def decline(state):
        # Out of tries. A failed answer could contain invented quotes, so it isn't shown.
        return {"status": "declined", "answer": DECLINE, "citations": [],
                "steps": [{"step": "done", "status": "declined",
                           "last_problem": state["problem"]}]}

    def route(state):
        if not state["problem"]:
            return "finish"
        if state["attempt"] <= max_retries:
            return "rewrite"
        return "decline"

    graph = StateGraph(State)
    for name, fn in [("expand", expand), ("retrieve", retrieve), ("draft", draft),
                     ("verify", verify), ("rewrite", rewrite), ("finish", finish),
                     ("decline", decline)]:
        graph.add_node(name, fn)
    graph.add_edge(START, "expand")
    graph.add_edge("expand", "retrieve")
    graph.add_edge("retrieve", "draft")
    graph.add_edge("draft", "verify")
    graph.add_conditional_edges("verify", route,
                                {"finish": "finish", "rewrite": "rewrite", "decline": "decline"})
    graph.add_edge("rewrite", "retrieve")      # the loop
    graph.add_edge("finish", END)
    graph.add_edge("decline", END)
    return graph.compile()


def stream_agent(question, retriever, **options):
    """
    Yields each step as it happens ({"step": "retrieve", ...}), then a final
    {"step": "result", ...}. The API streams these to the browser.
    """
    app = build_graph(retriever, **options)
    state, start = {"question": question, "steps": []}, time.perf_counter()
    for update in app.stream(state, stream_mode="updates"):
        for node, changes in update.items():
            for step in changes.get("steps", []):
                yield step
            state.update({k: v for k, v in changes.items() if k != "steps"})
    report = state.get("report", {})
    yield {"step": "result", "status": state.get("status"), "answer": state.get("answer"),
           "pages": [p["printed_page"] for p in state.get("pages", [])],
           "citations": report.get("citations", []) if state.get("status") == "answered" else [],
           "searches": len(state.get("queries", [])),
           "ms": round((time.perf_counter() - start) * 1000)}


def run_agent(question, retriever, **options):
    """Run to the end. Returns (final result, list of steps)."""
    steps = list(stream_agent(question, retriever, **options))
    return steps[-1], steps[:-1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--max-retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--offset", type=int, default=PAGE_OFFSET)
    args = parser.parse_args()

    from retriever import Retriever
    for step in stream_agent(args.question, Retriever(), max_retries=args.max_retries,
                             offset=args.offset):
        if step["step"] == "result":
            print(f"\n{step['answer']}\n")
            for c in step["citations"]:
                print(f'  [{"ok " if c["verified"] else "NOT FOUND"}] p. {c.get("page")}: '
                      f'"{c.get("quote")}"')
            print(f"\n{step['status']} after {step['searches']} search(es), {step['ms']} ms")
        else:
            details = {k: v for k, v in step.items() if k not in ("step", "answer")}
            print(f"- {step['step']}: {json.dumps(details, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
