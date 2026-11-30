"""
step 7: evaluation

1. retrieval (cheap: one LLM call per question, cached):
   3 search methods x 4 query strategies, measured on your test questions
       python evaluate.py

2. answers (two LLM calls per question... one, since expansions are cached):
   generates answers with one configuration, checks citations automatically,
   and writes a CSV for you to grade correctness by hand.
       python evaluate.py --answers --method hybrid --strategy expanded

test questions live in eval/questions.jsonl, one per line:
   {"question": "what is a DFA", "pages": [35], "type": "text"}
   pages = PRINTED page numbers where the answer is (any of them counts as correct)
   type  = text | math | diagram   (lets you report results per type)
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

from answer import PAGE_OFFSET, answer_from_queries, expand_query, search_queries
from llm import model_name
from retriever import Retriever

EVAL_DIR = Path("eval")
QUESTIONS = EVAL_DIR / "questions.jsonl"
EXPANSIONS = EVAL_DIR / "expansions.json"

METHODS = ["keyword", "semantic", "hybrid"]
STRATEGIES = ["none", "glued", "separate", "expanded"]   # "none" = no query expansion
RETRIEVE_CHUNKS = 10   # chunks retrieved per search when measuring ranks
ANSWER_CHUNKS = 4      # chunks given to the LLM when answering (same as the app)


# ---------------- loading ----------------

def load_questions():
    questions, seen = [], set()
    for line_no, line in enumerate(QUESTIONS.open(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            q = json.loads(line)
        except json.JSONDecodeError as e:
            raise SystemExit(f"{QUESTIONS} line {line_no} isn't valid JSON: {e}")
        key = q["question"].strip().lower()
        if key in seen:   # a repeated question would count twice and skew the scores
            print(f"  skipping duplicate (line {line_no}): {q['question']}")
            continue
        seen.add(key)
        q.setdefault("type", "text")
        questions.append(q)
    return questions


def get_expansions(questions, refresh=False):
    """Expand each question once and cache it, so re-running the evaluation is free."""
    cache = {}
    if EXPANSIONS.exists() and not refresh:
        cache = json.loads(EXPANSIONS.read_text())
    missing = [q["question"] for q in questions if q["question"] not in cache]
    for i, text in enumerate(missing, start=1):
        print(f"  expanding ({i}/{len(missing)}) with {model_name()}: {text}")
        cache[text] = expand_query(text)
        EXPANSIONS.write_text(json.dumps(cache, indent=2))   # save as we go
        time.sleep(1)   # be gentle with free-tier rate limits
    return cache


def queries_for(question, expansion, strategy):
    if strategy == "none" or expansion.strip().lower() == question.strip().lower():
        return [question]
    return search_queries([question, expansion], strategy)


# ---------------- metrics ----------------

def page_order(results):
    """Chunks -> distinct PDF pages in rank order (two chunks from one page count once)."""
    pages = []
    for r in results:
        if r["page"] not in pages:
            pages.append(r["page"])
    return pages


def first_correct_rank(pages, gold_pdf_pages):
    """1-based rank of the first correct page, or None if no correct page was retrieved."""
    for rank, page in enumerate(pages, start=1):
        if page in gold_pdf_pages:
            return rank
    return None


def summarize(ranks):
    """
    Hit@1: the top page is correct.  Hit@3: a correct page is in the top 3.
    MRR (mean reciprocal rank): average of 1/rank; 1.0 = always first, 0 = never found.
    """
    n = len(ranks) or 1
    return {
        "hit@1": sum(1 for r in ranks if r == 1) / n,
        "hit@3": sum(1 for r in ranks if r and r <= 3) / n,
        "mrr": sum(1 / r for r in ranks if r) / n,
    }


# ---------------- 1. retrieval ----------------

def evaluate_retrieval(retriever, questions, expansions, offset):
    # Questions the book doesn't answer ("pages": []) have no right page to find,
    # so they only count in the answer check (should the system decline?).
    questions = [q for q in questions if q["pages"]]
    rows, per_question = [], []
    types = sorted({q["type"] for q in questions})
    for method in METHODS:
        for strategy in STRATEGIES:
            ranks, ranks_by_type = [], {t: [] for t in types}
            for q in questions:
                gold = {p + offset for p in q["pages"]}
                qs = queries_for(q["question"], expansions[q["question"]], strategy)
                pages = page_order(retriever.search_many(qs, k=RETRIEVE_CHUNKS, mode=method))
                rank = first_correct_rank(pages, gold)
                ranks.append(rank)
                ranks_by_type[q["type"]].append(rank)
                per_question.append({
                    "question": q["question"], "type": q["type"],
                    "method": method, "strategy": strategy,
                    "gold_pages": " ".join(str(p) for p in q["pages"]),
                    "rank_of_first_correct": rank or "",
                    "top_pages_printed": " ".join(str(p - offset) for p in pages[:5]),
                })
            row = {"method": method, "strategy": strategy, **summarize(ranks)}
            for t in types:
                row[f"hit@3 {t}"] = summarize(ranks_by_type[t])["hit@3"]
            rows.append(row)
    return rows, per_question, types


def markdown_table(rows, types):
    head = ["Method", "Query strategy", "Hit@1", "Hit@3", "MRR"] + [f"Hit@3 ({t})" for t in types]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    best = max(rows, key=lambda r: (r["mrr"], r["hit@3"]))
    for r in rows:
        cells = [r["method"], r["strategy"], f"{r['hit@1']:.0%}", f"{r['hit@3']:.0%}",
                 f"{r['mrr']:.2f}"] + [f"{r[f'hit@3 {t}']:.0%}" for t in types]
        if r is best:
            cells = [f"**{c}**" for c in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines), best


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------- 2. answers ----------------

ABSTAIN = "couldn't find this"


def cited_pages(answer):
    """
    Page numbers cited in an answer. Handles every format the model uses:
    [p. 35]   [p. 35, p. 36]   [pp. 35-36]
    """
    pages = set()
    for inside in re.findall(r"\[([^\[\]]+)\]", answer):
        if not re.search(r"\bpp?\.", inside):     # skip brackets that aren't citations, e.g. [0,1]
            continue
        for start, end in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?", inside):
            first = int(start)
            last = int(end) if end else first
            pages.update(range(first, min(last, first + 10) + 1))
    return pages


def evaluate_answers(retriever, questions, expansions, method, strategy, offset):
    rows = []
    for i, q in enumerate(questions, start=1):
        print(f"  answering ({i}/{len(questions)}): {q['question']}")
        text, expansion = q["question"], expansions[q["question"]]
        if strategy == "none" or expansion.strip().lower() == text.strip().lower():
            qs, combine = [text], "glued"          # one query: combine has no effect
        else:
            qs, combine = [text, expansion], strategy
        out = answer_from_queries(text, qs, retriever, k=ANSWER_CHUNKS, mode=method,
                                  offset=offset, combine=combine)
        retrieved = {p["printed_page"] for p in out["pages"]}
        cited = cited_pages(out["answer"])
        gold = set(q["pages"])
        abstained = ABSTAIN in out["answer"].lower()
        rows.append({
            "question": q["question"], "type": q["type"],
            "gold_pages": " ".join(map(str, sorted(gold))),
            "retrieved_pages": " ".join(map(str, sorted(retrieved))),
            "cited_pages": " ".join(map(str, sorted(cited))),
            "gold_retrieved": bool(gold & retrieved),
            "cites_gold": bool(gold & cited),
            # A citation to a page the model was never shown is invented:
            "invented_citation": bool(cited - retrieved),
            "no_citation": not cited and not abstained,   # declining needs no citation
            "abstained": abstained,
            "unanswerable": not gold,   # book doesn't cover it: the right move is to decline
            "answer": out["answer"],
            "your_grade (correct / partly / wrong)": "",
            "notes": "",
        })
        time.sleep(1)
    return rows


def answer_summary(rows):
    answerable = [r for r in rows if not r["unanswerable"]]
    unanswerable = [r for r in rows if r["unanswerable"]]

    def pct(subset, key):
        return f"{sum(1 for r in subset if r[key]) / len(subset):.0%}" if subset else "n/a"

    found = [r for r in answerable if r["gold_retrieved"]]
    missed = [r for r in answerable if not r["gold_retrieved"]]
    count = lambda subset, key, want=True: sum(1 for r in subset if bool(r[key]) == want)

    lines = [
        "| Metric | Value |", "|---|---|",
        f"| Answerable questions | {len(answerable)} |",
        f"| Correct page was retrieved | {pct(answerable, 'gold_retrieved')} "
        f"({len(found)}/{len(answerable)}) |",
        f"| ...when it was: answered (didn't decline) | "
        f"{count(found, 'abstained', False)}/{len(found)} |",
        f"| ...when it wasn't: declined instead of guessing | "
        f"{count(missed, 'abstained')}/{len(missed)} |",
        f"| Answer cites a correct page | {pct(answerable, 'cites_gold')} |",
        f"| Answer cites a page it was never shown (invented) | {pct(rows, 'invented_citation')} |",
        f"| Answered without any citation | {pct(rows, 'no_citation')} |",
    ]
    if unanswerable:
        declined = sum(1 for r in unanswerable if r["abstained"])
        lines.append(f"| Correctly declined questions the book doesn't cover | "
                     f"{declined}/{len(unanswerable)} |")
    return "\n".join(lines)


# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also generate and check answers")
    parser.add_argument("--method", default="hybrid", choices=METHODS)
    parser.add_argument("--strategy", default="expanded", choices=STRATEGIES)
    parser.add_argument("--refresh-expansions", action="store_true",
                        help="re-run query expansion (e.g. after changing the LLM or prompt)")
    parser.add_argument("--offset", type=int, default=PAGE_OFFSET)
    args = parser.parse_args()

    questions = load_questions()
    print(f"{len(questions)} test questions, LLM for expansion: {model_name()}")
    expansions = get_expansions(questions, refresh=args.refresh_expansions)
    retriever = Retriever()

    print("\nEvaluating retrieval...")
    rows, per_question, types = evaluate_retrieval(retriever, questions, expansions, args.offset)
    table, best = markdown_table(rows, types)
    print(f"\n{table}\n\nBest: {best['method']} + {best['strategy']} (by MRR)")
    n_answerable = sum(1 for q in questions if q["pages"])
    (EVAL_DIR / "retrieval_results.md").write_text(
        f"Retrieval results on {n_answerable} answerable questions "
        f"(expansion by {model_name()}, top {RETRIEVE_CHUNKS} chunks)\n\n{table}\n")
    write_csv(EVAL_DIR / "retrieval_per_question.csv", per_question)
    print(f"Saved eval/retrieval_results.md and eval/retrieval_per_question.csv")

    if args.answers:
        print(f"\nGenerating answers with {args.method} + {args.strategy} ({model_name()})...")
        answer_rows = evaluate_answers(retriever, questions, expansions,
                                       args.method, args.strategy, args.offset)
        summary = answer_summary(answer_rows)
        print(f"\n{summary}")
        (EVAL_DIR / "answer_results.md").write_text(
            f"Answer checks on {len(questions)} questions "
            f"({args.method} + {args.strategy}, {model_name()})\n\n{summary}\n")
        write_csv(EVAL_DIR / "answers_for_grading.csv", answer_rows)
        print("Saved eval/answer_results.md and eval/answers_for_grading.csv "
              "(open the CSV and fill in the grade column)")


if __name__ == "__main__":
    main()