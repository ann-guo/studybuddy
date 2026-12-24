"""
step 3: answer a question from the textbook, with page citations

    question
      -> 1. query expansion (LLM spells out abbreviations: "DFA" -> "deterministic finite automaton")
      -> 2. hybrid search (retriever.py)
      -> 3. group the retrieved chunks by page
      -> 4. LLM writes an answer using ONLY those pages, citing [p. 35]
      -> 5. (--structured) the answer comes back as JSON with an exact quote per
            citation, and checks.py confirms each quote is really on that page

every step is timed, so you can see where the seconds go.

run:
    python answer.py "what is a DFA"
    python answer.py "what is a DFA" --no-expand     # see the difference expansion makes
    python answer.py "what is a DFA" --structured    # JSON answer + quote checking
"""

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

from checks import citation_report
from llm import RateLimitError, generate, generate_json
from retriever import Retriever

INFO_FILE = Path("data/index_info.json")   # written by ingest.py


def load_page_offset():
    """
    Printed page = PDF page - offset. Each book has its own offset, saved by
    `ingest.py --page-offset N` with the index, so switching books needs no code edits.
    """
    try:
        info = json.loads(INFO_FILE.read_text())
    except (OSError, ValueError):
        return 0
    if "page_offset" not in info:
        print("Note: no page offset saved with this index, so citations use PDF page numbers. "
              "Re-run ingest.py with --page-offset N to cite the book's printed pages.")
        return 0
    return int(info["page_offset"])


PAGE_OFFSET = load_page_offset()

EXPAND_PROMPT = """Rewrite this question as a short search query for a textbook.
- Spell out every abbreviation and keep the abbreviation too (for example: DFA -> deterministic finite automaton DFA).
- Add at most 3 terms the textbook itself would use for this exact concept.
- Keep exact labels from the question unchanged (for example: Example 1.38, Theorem 2.3, N1).
- Do NOT add generic words such as textbook, theory, computer science, algorithm, topic, or definition (unless the question asks for a definition).
Reply with the search query only, on one line, with no explanation.

Question: {question}"""

ANSWER_SYSTEM = """You are StudyBuddy, a patient tutor. Answer the student's question using ONLY the textbook excerpts provided.
Rules:
- After every claim, cite the page it came from, like [p. 35].
- Keep every condition and qualifier the book states (for example "exactly one", "for each", "if and only if"). Do not simplify them away.
- If the excerpts do not contain the answer, reply exactly: "I couldn't find this in the retrieved pages." Do not guess or use outside knowledge.
- In the excerpts, ^{...} marks a superscript and _{...} a subscript: xy^{i}z means x y-to-the-power-i z, and q_{0} means q-sub-0. Write math in your answer the same way or in LaTeX.
- Be clear and concise: 2 to 6 sentences."""


# Structured answers: same rules, but the reply is JSON with an exact quote for each
# citation, so a program (not a person) can check the answer against the book.
STRUCTURED_RULES = """
Reply in JSON with exactly these fields:
{
  "found": true or false (false if the excerpts don't contain the answer),
  "answer": "your answer, citing pages like [p. 35] (or the exact refusal sentence if found is false)",
  "citations": [{"page": 35, "quote": "a short phrase copied word for word from that page"}]
}
- Give one citation for each page you cite. Each quote must be 5 to 25 words, copied exactly, not paraphrased.
- If found is false, citations must be an empty list."""

ANSWER_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "found": {"type": "BOOLEAN"},
        "answer": {"type": "STRING"},
        "citations": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {"page": {"type": "INTEGER"}, "quote": {"type": "STRING"}},
            "required": ["page", "quote"]}},
    },
    "required": ["found", "answer", "citations"],
}


@contextmanager
def timed(timings, step):
    """with timed(timings, "search"): ...  -> timings["search"] = milliseconds it took"""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[step] = round((time.perf_counter() - start) * 1000)


def expand_query(question):
    """Ask the LLM for a better search query. Falls back to the original if the reply is empty."""
    reply = generate(EXPAND_PROMPT.format(question=question), temperature=0)
    first_line = reply.strip().splitlines()[0].strip().strip('"') if reply.strip() else ""
    return first_line or question


def group_by_page(results, offset=PAGE_OFFSET):
    """
    Several chunks often come from the same page. Merge them so the LLM sees each page
    once and cites it once. Pages stay in rank order (best first).
    """
    pages = {}
    for r in results:
        pages.setdefault(r["page"], []).append(r["text"])
    return [
        {"pdf_page": page, "printed_page": page - offset, "text": "\n...\n".join(texts)}
        for page, texts in pages.items()
    ]


def build_prompt(question, pages):
    excerpts = "\n\n".join(f"[p. {p['printed_page']}]\n{p['text']}" for p in pages)
    return f"Textbook excerpts:\n\n{excerpts}\n\nQuestion: {question}"


COMBINE_MODES = ["glued", "separate", "expanded"]   # first = default


def search_queries(queries, combine):
    """
    How to use the original question + its expansion. Which is best is an empirical
    question, so the evaluation compares all three:
      separate - search each version on its own, merge rankings with RRF
                 (favors pages BOTH versions like; noise in one can't dominate)
      glued    - one search with both versions joined into a single query
      expanded - search only the expanded version (best when the original
                 wording doesn't match the book, e.g. "DFA" vs "finite automaton")
    """
    if len(queries) == 1:
        return queries
    if combine == "glued":
        return [" ".join(queries)]
    if combine == "expanded":
        return queries[-1:]
    return queries


def answer(question, retriever, k=4, mode="hybrid", expand=True, offset=PAGE_OFFSET,
           combine="glued", structured=False):
    """
    Returns a dict with:
      answer   - the LLM's cited answer
      queries  - the original question, plus the expanded version (if any)
      searched - what was actually searched, after applying `combine`
      pages    - the grouped pages the LLM saw
      results  - the raw search results (for showing sources)
      checks   - citation report from checks.py (invented pages, verified quotes)
      timings  - milliseconds per step: expand, search, generate, total
    """
    timings = {}
    start = time.perf_counter()
    queries = [question]
    if expand:
        with timed(timings, "expand"):
            expanded = expand_query(question)
        if expanded.strip().lower() != question.strip().lower():
            queries.append(expanded)
    out = answer_from_queries(question, queries, retriever, k, mode, offset, combine,
                              structured)
    out["timings"] = {**timings, **out["timings"],
                      "total": round((time.perf_counter() - start) * 1000)}
    return out


def generate_answer(question, pages, structured=False):
    """
    The LLM step on its own (the agent reuses it).
    Returns (answer_text, citations); citations is [] unless structured.
    """
    prompt = build_prompt(question, pages)
    if not structured:
        return generate(prompt, system=ANSWER_SYSTEM), []
    try:
        data = generate_json(prompt, system=ANSWER_SYSTEM + STRUCTURED_RULES,
                             schema=ANSWER_SCHEMA)
    except RateLimitError:
        raise       # asking again would only hit the same limit
    except RuntimeError:
        # broken JSON twice in a row: fall back to a plain answer rather than failing
        return generate(prompt, system=ANSWER_SYSTEM), []
    citations = data.get("citations") or []
    return str(data.get("answer", "")).strip(), [c for c in citations if isinstance(c, dict)]


def answer_from_queries(question, queries, retriever, k=4, mode="hybrid",
                        offset=PAGE_OFFSET, combine="glued", structured=False):
    """Search + answer, given queries that are already expanded (the evaluation reuses this)."""
    timings = {}
    searched = search_queries(queries, combine)
    with timed(timings, "search"):
        results = retriever.search_many(searched, k=k, mode=mode)
    pages = group_by_page(results, offset)
    with timed(timings, "generate"):
        reply, citations = generate_answer(question, pages, structured)
    return {"answer": reply, "queries": queries, "searched": searched,
            "pages": pages, "results": results, "timings": timings,
            "checks": citation_report(reply, citations, pages)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--k", type=int, default=4, help="chunks to retrieve")
    parser.add_argument("--no-expand", action="store_true", help="skip query expansion")
    parser.add_argument("--offset", type=int, default=PAGE_OFFSET)
    parser.add_argument("--combine", default="glued", choices=COMBINE_MODES,
                        help="how to use the original + expanded query (see search_queries)")
    parser.add_argument("--structured", action="store_true",
                        help="JSON answer with a quote per citation, then check the quotes")
    parser.add_argument("--json", action="store_true", help="print the whole result as JSON")
    args = parser.parse_args()

    out = answer(args.question, Retriever(), k=args.k, expand=not args.no_expand,
                 offset=args.offset, combine=args.combine, structured=args.structured)
    if args.json:
        print(json.dumps({key: v for key, v in out.items() if key != "results"},
                         indent=2, ensure_ascii=False))
        return
    print("\nSearched for: " + "  +  ".join(f'"{q}"' for q in out["searched"]))
    print(f"\n{out['answer']}")
    print("\nSources: " + ", ".join(f"p. {p['printed_page']}" for p in out["pages"]))
    report = out["checks"]
    if report["invented_pages"]:
        print(f"WARNING: cites pages it was never shown: {report['invented_pages']}")
    for c in report["citations"]:
        mark = "ok " if c["verified"] else "NOT FOUND"
        print(f'  [{mark}] p. {c.get("page")}: "{c.get("quote")}"')
    print("\nTime (ms): " + ", ".join(f"{step} {ms}" for step, ms in out["timings"].items()))


if __name__ == "__main__":
    main()