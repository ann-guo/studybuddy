"""
step 7: evaluation

1. retrieval (cheap: one LLM call per question, cached):
   3 search methods x 4 query strategies, measured on your test questions
       python evaluate.py

2. answers (two LLM calls per question... one, since expansions are cached):
   generates answers with one configuration, checks citations automatically,
   and writes a CSV for you to grade correctness by hand.
       python evaluate.py --answers
   (uses hybrid + glued, the app's setup, unless you pass --method / --strategy)

3. agent vs. pipeline: the same questions through the self-correcting agent (agent.py),
   then a side-by-side table in eval/comparison.md. --judge adds the LLM judge's grade
   (judge.py) to every answer, so the comparison doesn't wait on hand grading.
       python evaluate.py --answers --agent --judge
       python evaluate.py --answers --agent --judge --limit 5     # a cheap trial run first
   --limit runs save to eval/trial/, so they never replace the real results.

4. held-out questions: questions marked "split": "test" are left out of every run unless
   you ask for them, because a question you tuned on can't tell you how the system does
   on new ones.
       python evaluate.py                  # dev questions only (the default)
       python evaluate.py --split test     # held-out only: ONE setup, not all 12
       python evaluate.py --split all --answers --agent --judge    # both, reported separately
   only one setup is scored on the held-out questions on purpose: picking the best of 12
   on them would be tuning on them.

test questions live in eval/questions.jsonl, one per line:
   {"question": "what is a DFA", "pages": [35], "type": "text"}
   pages = PRINTED page numbers where the answer is (any of them counts as correct)
   type  = text | math | diagram   (lets you report results per type)
   split = dev | test              (optional, dev if missing; test = held-out)
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

from answer import PAGE_OFFSET, answer_from_queries, expand_query, search_queries
from checks import cited_pages
from llm import model_name
from retriever import Retriever

EVAL_DIR = Path("eval")
QUESTIONS = EVAL_DIR / "questions.jsonl"
EXPANSIONS = EVAL_DIR / "expansions.json"

METHODS = ["keyword", "semantic", "hybrid"]
STRATEGIES = ["none", "glued", "separate", "expanded"]   # "none" = no query expansion
SPLITS = ["dev", "test"]   # dev = used while building; test = held-out
SPLIT_NAMES = {"dev": "dev questions", "test": "held-out questions"}
RETRIEVE_CHUNKS = 10   # chunks retrieved per search when measuring ranks
ANSWER_CHUNKS = 4      # chunks given to the LLM when answering (same as the app)


# ---------------- loading ----------------

def load_questions(split="dev"):
    """split: "dev" (default), "test" (held-out) or "all"."""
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
        q.setdefault("split", "dev")
        if q["split"] not in SPLITS:   # a typo here would quietly leak a held-out question
            raise SystemExit(f'{QUESTIONS} line {line_no}: "split" must be one of {SPLITS}, '
                             f'not {q["split"]!r}')
        questions.append(q)
    return questions if split == "all" else [q for q in questions if q["split"] == split]


def by_split(rows):
    """Questions or answer rows -> {"dev": [...], "test": [...]}, leaving out empty splits."""
    groups = {s: [r for r in rows if r["split"] == s] for s in SPLITS}
    return {s: group for s, group in groups.items() if group}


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

def evaluate_retrieval(retriever, questions, expansions, offset, setups=None):
    """setups: [(method, strategy)] to score; default = all 12 combinations."""
    # Questions the book doesn't answer ("pages": []) have no right page to find,
    # so they only count in the answer check (should the system decline?).
    questions = [q for q in questions if q["pages"]]
    rows, per_question = [], []
    types = sorted({q["type"] for q in questions})
    for method, strategy in setups or [(m, s) for m in METHODS for s in STRATEGIES]:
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


def save_answers(path, rows):
    """Like write_csv, but if the old file has hand grades in it, set it aside first."""
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            graded = any((r.get(GRADE_COLUMN) or "").strip() for r in csv.DictReader(f))
        if graded:
            kept = path.with_name(f"{path.stem}_graded_{time.strftime('%Y%m%d-%H%M%S')}.csv")
            path.rename(kept)
            print(f"  {path.name} had your hand grades in it, so it was kept as {kept.name}")
    write_csv(path, rows)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


# ---------------- 2. answers ----------------

ABSTAIN = "couldn't find this"
GRADE_COLUMN = "your_grade (correct / partly / wrong)"


def evaluate_answers(retriever, questions, expansions, method, strategy, offset, judge=False):
    rows = []
    for i, q in enumerate(questions, start=1):
        print(f"  answering ({i}/{len(questions)}): {q['question']}")
        text, expansion = q["question"], expansions[q["question"]]
        if strategy == "none" or expansion.strip().lower() == text.strip().lower():
            qs, combine = [text], "glued"          # one query: combine has no effect
        else:
            qs, combine = [text, expansion], strategy
        start = time.perf_counter()
        out = answer_from_queries(text, qs, retriever, k=ANSWER_CHUNKS, mode=method,
                                  offset=offset, combine=combine)
        ms = round((time.perf_counter() - start) * 1000)
        rows.append(answer_row(q, out["answer"], out["pages"], ms, searches=1, judge=judge))
        time.sleep(1)
    return rows


def evaluate_agent(retriever, questions, offset, judge=False):
    """Same questions through agent.py. Its expansion isn't cached (the agent does its own)."""
    from agent import build_graph
    app = build_graph(retriever, offset=offset)
    rows = []
    for i, q in enumerate(questions, start=1):
        print(f"  agent ({i}/{len(questions)}): {q['question']}")
        start = time.perf_counter()
        final = app.invoke({"question": q["question"], "steps": []})
        ms = round((time.perf_counter() - start) * 1000)
        rows.append(answer_row(q, final["answer"], final.get("pages", []), ms,
                               searches=len(final.get("queries", [])), judge=judge))
        time.sleep(1)
    return rows


def answer_row(q, answer_text, pages, ms, searches, judge=False):
    """One CSV row: automatic citation checks (+ the LLM judge's grade if judge=True)."""
    retrieved = {p["printed_page"] for p in pages}
    cited = cited_pages(answer_text)
    gold = set(q["pages"])
    abstained = ABSTAIN in answer_text.lower()
    row = {
        "question": q["question"], "type": q["type"], "split": q["split"],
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
        "searches": searches,
        "ms": ms,
        "answer": answer_text,
        GRADE_COLUMN: "",
        "notes": "",
    }
    if judge:
        from judge import judge_answer
        try:
            verdict = judge_answer(q["question"], answer_text, pages)
            row["judge_grade"] = verdict["grade"]
            row["faithfulness"] = "" if verdict["faithfulness"] is None else verdict["faithfulness"]
        except RuntimeError as e:
            print(f"    judge failed: {e}")
            row["judge_grade"], row["faithfulness"] = "", ""
    return row


def answer_summary(rows):
    return "\n".join(["| Metric | Value |", "|---|---|"] +
                     [f"| {name} | {value} |" for name, value in answer_metrics(rows).items()])


def answer_metrics(rows):
    """Metric name -> value, in display order (shared by the summary and the comparison)."""
    answerable = [r for r in rows if not r["unanswerable"]]
    unanswerable = [r for r in rows if r["unanswerable"]]

    def pct(subset, key):
        return f"{sum(1 for r in subset if r[key]) / len(subset):.0%}" if subset else "n/a"

    found = [r for r in answerable if r["gold_retrieved"]]
    missed = [r for r in answerable if not r["gold_retrieved"]]
    count = lambda subset, key, want=True: sum(1 for r in subset if bool(r[key]) == want)

    m = {
        "Answerable questions": len(answerable),
        "Correct page was retrieved": f"{pct(answerable, 'gold_retrieved')} "
                                      f"({len(found)}/{len(answerable)})",
        "...when it was: answered (didn't decline)":
            f"{count(found, 'abstained', False)}/{len(found)}",
        "...when it wasn't: declined instead of guessing":
            f"{count(missed, 'abstained')}/{len(missed)}",
        "Answer cites a correct page": pct(answerable, "cites_gold"),
        "Answer cites a page it was never shown (invented)": pct(rows, "invented_citation"),
        "Answered without any citation": pct(rows, "no_citation"),
    }
    if unanswerable:
        declined = sum(1 for r in unanswerable if r["abstained"])
        m["Correctly declined questions the book doesn't cover"] = f"{declined}/{len(unanswerable)}"
    times = sorted(r["ms"] for r in rows if "ms" in r)
    if times:
        m["Median time per question"] = f"{times[len(times) // 2] / 1000:.1f} s"
        m["Slowest question"] = f"{times[-1] / 1000:.1f} s"
        m["Searches per question (average)"] = \
            f"{sum(r['searches'] for r in rows) / len(rows):.1f}"
    judged = [r for r in rows if r.get("judge_grade")]
    if judged:
        for grade in ["correct", "partly", "wrong", "declined"]:
            m[f"Judge: {grade}"] = sum(1 for r in judged if r["judge_grade"] == grade)
        faith = [float(r["faithfulness"]) for r in judged if r["faithfulness"] != ""]
        if faith:
            m["Judge: average faithfulness"] = f"{sum(faith) / len(faith):.2f}"
    return m


def report_by_split(rows, make_table):
    """One table per split, so held-out results are never averaged into the dev ones."""
    groups = by_split(rows)
    if len(groups) == 1:
        return make_table(rows)
    return "\n\n".join(f"## {SPLIT_NAMES[s].capitalize()} ({len({r['question'] for r in group})})"
                       f"\n\n{make_table(group)}"
                       for s, group in groups.items())


def comparison_table(named_rows):
    """Side by side: {"pipeline": rows, "agent": rows} -> one markdown table."""
    metrics = {name: answer_metrics(rows) for name, rows in named_rows.items()}
    names = list(metrics)
    keys = list(dict.fromkeys(k for m in metrics.values() for k in m))
    lines = ["| Metric | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    lines += [f"| {k} | " + " | ".join(str(metrics[n].get(k, "")) for n in names) + " |"
              for k in keys]
    return "\n".join(lines)


# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also generate and check answers")
    parser.add_argument("--method", default="hybrid", choices=METHODS)
    # glued = what the app, the API and the agent use, so the comparison is like for like
    parser.add_argument("--strategy", default="glued", choices=STRATEGIES)
    parser.add_argument("--split", default="dev", choices=SPLITS + ["all"],
                        help="which questions: dev (default), test (held-out) or all")
    parser.add_argument("--refresh-expansions", action="store_true",
                        help="re-run query expansion (e.g. after changing the LLM or prompt)")
    parser.add_argument("--offset", type=int, default=PAGE_OFFSET)
    parser.add_argument("--agent", action="store_true",
                        help="also answer with the self-correcting agent and compare")
    parser.add_argument("--judge", action="store_true",
                        help="grade every answer with the LLM judge (2 extra LLM calls each)")
    parser.add_argument("--limit", type=int, help="only use the first N questions (a trial run, "
                        "saved to eval/trial/)")
    parser.add_argument("--tag", help="add to the retrieval output file names, e.g. --tag bge "
                        "writes eval/experiments/retrieval_results_bge.md (so runs don't overwrite each other)")
    parser.add_argument("--skip-retrieval", action="store_true",
                        help="skip the retrieval table (when you only want answers)")
    args = parser.parse_args()

    questions = load_questions(args.split)[:args.limit]
    if not questions:
        raise SystemExit(f'No "{args.split}" questions in {QUESTIONS}. Held-out questions need '
                         '"split": "test" on their line.')
    counts = ", ".join(f"{len(group)} {SPLIT_NAMES[s]}" for s, group in by_split(questions).items())
    print(f"{counts}, LLM for expansion: {model_name()}")
    if args.split == "dev":
        held_out = len(load_questions("test"))
        if held_out:
            print(f"  ({held_out} held-out questions left out; --split test or all includes them)")
    # dev keeps the original file names; other runs get their own, so nothing is overwritten
    out_dir = EVAL_DIR / "trial" if args.limit else EVAL_DIR
    out_dir.mkdir(exist_ok=True)
    suffix = "" if args.split == "dev" else f"_{args.split}"
    expansions = get_expansions(questions, refresh=args.refresh_expansions)
    retriever = Retriever()

    if not args.skip_retrieval:
        for split, group in by_split(questions).items():
            setups = [(args.method, args.strategy)] if split == "test" else None
            run_retrieval_eval(retriever, group, expansions, args.offset, args.tag,
                               out_dir, split, setups)

    compared = {}
    if args.answers:
        print(f"\nGenerating answers with {args.method} + {args.strategy} ({model_name()})...")
        answer_rows = evaluate_answers(retriever, questions, expansions,
                                       args.method, args.strategy, args.offset, args.judge)
        summary = report_by_split(answer_rows, answer_summary)
        print(f"\n{summary}")
        (out_dir / f"answer_results{suffix}.md").write_text(
            f"Answer checks on {counts} "
            f"({args.method} + {args.strategy}, {model_name()})\n\n{summary}\n")
        save_answers(out_dir / f"answers_for_grading{suffix}.csv", answer_rows)
        print(f"Saved {out_dir}/answer_results{suffix}.md and answers_for_grading{suffix}.csv "
              "(open the CSV and fill in the grade column)")
        compared[f"pipeline ({args.method} + {args.strategy})"] = answer_rows

    if args.agent:
        print(f"\nAnswering with the agent ({model_name()})...")
        agent_rows = evaluate_agent(retriever, questions, args.offset, args.judge)
        print(f"\n{report_by_split(agent_rows, answer_summary)}")
        save_answers(out_dir / f"answers_for_grading_agent{suffix}.csv", agent_rows)
        print(f"Saved {out_dir}/answers_for_grading_agent{suffix}.csv")
        compared["agent"] = agent_rows

    if len(compared) > 1:
        all_rows = [{**r, "system": name} for name, rows in compared.items() for r in rows]
        table = report_by_split(all_rows, lambda group: comparison_table(
            {name: [r for r in group if r["system"] == name] for name in compared}))
        print(f"\n{table}")
        note = ("Note: the agent can see up to 6 pages across its searches; the pipeline sees "
                "the pages from 4 chunks. The agent also expands each question itself (not "
                "from the cache), so its first search can differ from the pipeline's, and its "
                "time includes that LLM call while the pipeline's doesn't.")
        (out_dir / f"comparison{suffix}.md").write_text(
            f"Pipeline vs. agent on {counts} ({model_name()})\n\n{table}\n\n{note}\n")
        print(f"Saved {out_dir}/comparison{suffix}.md")


def run_retrieval_eval(retriever, questions, expansions, offset, tag=None,
                       out_dir=EVAL_DIR, split="dev", setups=None):
    from config import EMBED_MODEL, QUERY_PREFIX
    suffix = ("_test" if split == "test" else "") + (f"_{tag}" if tag else "")
    if tag and out_dir == EVAL_DIR:
        out_dir = EVAL_DIR / "experiments"   # tagged runs are experiments
    n_answerable = sum(1 for q in questions if q["pages"])
    if not n_answerable:
        print(f"\nNo answerable {SPLIT_NAMES[split]}, so no retrieval to score.")
        return
    print(f"\nEvaluating retrieval on the {SPLIT_NAMES[split]}...")
    rows, per_question, types = evaluate_retrieval(retriever, questions, expansions, offset, setups)
    table, best = markdown_table(rows, types)
    print(f"\n{table}")
    if len(rows) > 1:
        print(f"\nBest: {best['method']} + {best['strategy']} (by MRR)")
    prefix_note = f', query prefix "{QUERY_PREFIX.strip()}"' if QUERY_PREFIX else ""
    kind = "answerable held-out" if split == "test" else "answerable"
    out_dir.mkdir(exist_ok=True)
    (out_dir / f"retrieval_results{suffix}.md").write_text(
        f"Retrieval results on {n_answerable} {kind} questions "
        f"(embeddings: {EMBED_MODEL}{prefix_note}; expansion by {model_name()}, "
        f"top {RETRIEVE_CHUNKS} chunks)\n\n{table}\n")
    write_csv(out_dir / f"retrieval_per_question{suffix}.csv", per_question)
    print(f"Saved {out_dir}/retrieval_results{suffix}.md and retrieval_per_question{suffix}.csv")


if __name__ == "__main__":
    main()
