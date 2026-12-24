"""
step 8: automatic grading with an LLM judge (the idea behind RAGAS "faithfulness")

hand grading 40 answers takes an hour; this does it in a few minutes, so every change
to the system can be graded. but a judge is only useful if it agrees with a person,
so the first job is to measure that against your hand grades.

for each answer:
  1. split it into separate claims         ("a DFA has one start state [p. 35]")
  2. check each claim against the pages the model was shown: supported or not
  3. faithfulness = supported claims / all claims   (1.0 = nothing made up)
  4. also ask: does the answer actually address the question? (yes / partly / no)
then turn that into a grade (correct / partly / wrong / declined) and compare it
with your grade for the same question.

run:
    python judge.py eval/grading_glued.csv          # a CSV you graded by hand
    python judge.py eval/grading_glued.csv --limit 5   # try a few first
    python judge.py eval/grading_glued.csv --judge-model gemini-3.5-flash
        (a different model than the one that wrote the answers is a fairer judge:
         a model grading its own answers tends to agree with itself)

writes eval/judge_results.md (summary, no book text) and
       eval/judge_per_question.csv (claims and verdicts; keep it out of git)
"""

import argparse
import csv
import json
import time
from pathlib import Path

import llm
from answer import PAGE_OFFSET, group_by_page
from checks import is_decline

EVAL_DIR = Path("eval")
REQUESTS_PER_MINUTE = 12    # free-tier Gemini allows 15 for gemini-3.5-flash-lite
GRADE_COLUMN = "your_grade (correct / partly / wrong)"
ANSWER_CHUNKS = 4

CLAIMS_PROMPT = """Split this answer into separate factual claims, one fact per claim.
Keep each claim's page citation with it. Leave out filler like "Great question".

Answer:
{answer}

Reply in JSON: {{"claims": ["claim 1", "claim 2"]}}"""

VERIFY_SYSTEM = """You are a strict grader checking a tutor's answer against textbook excerpts.
A claim is SUPPORTED only if the excerpts state it or it follows directly from them.
Use only the excerpts, not your own knowledge: a claim that is true in general but not
in the excerpts is NOT supported. Dropping a qualifier the book states (for example
"exactly one" becoming "one") makes a claim NOT supported.
In the excerpts, ^{...} is a superscript and _{...} a subscript."""

VERIFY_PROMPT = """Textbook excerpts:

{excerpts}

Question: {question}

Claims from the answer:
{claims}

Reply in JSON:
{{"verdicts": [{{"claim": 1, "supported": true, "page": 35, "reason": "short reason"}}],
  "addresses_question": "yes" or "partly" or "no"}}
Give one verdict per claim, in order. "page" is the excerpt page that supports it, or null."""

VERDICT_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "verdicts": {"type": "ARRAY", "items": {
            "type": "OBJECT",
            "properties": {"claim": {"type": "INTEGER"}, "supported": {"type": "BOOLEAN"},
                           "page": {"type": "INTEGER", "nullable": True},
                           "reason": {"type": "STRING"}},
            "required": ["claim", "supported", "reason"]}},
        "addresses_question": {"type": "STRING", "enum": ["yes", "partly", "no"]},
    },
    "required": ["verdicts", "addresses_question"],
}


# ---------------- judging one answer ----------------

def extract_claims(answer):
    data = llm.generate_json(CLAIMS_PROMPT.format(answer=answer))
    claims = data.get("claims", []) if isinstance(data, dict) else data
    return [str(c).strip() for c in claims if str(c).strip()]


def judge_answer(question, answer, pages):
    """
    pages: what the model was shown (answer.group_by_page format).
    Returns {"declined", "claims", "verdicts", "faithfulness", "addresses_question", "grade"}.
    """
    if is_decline(answer):
        return {"declined": True, "claims": [], "verdicts": [], "faithfulness": None,
                "addresses_question": None, "grade": "declined"}

    claims = extract_claims(answer)
    if not claims:
        return {"declined": False, "claims": [], "verdicts": [], "faithfulness": None,
                "addresses_question": "no", "grade": "wrong"}

    excerpts = "\n\n".join(f"[p. {p['printed_page']}]\n{p['text']}" for p in pages)
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(claims, start=1))
    data = llm.generate_json(VERIFY_PROMPT.format(excerpts=excerpts, question=question,
                                                  claims=numbered),
                             system=VERIFY_SYSTEM, schema=VERDICT_SCHEMA)
    verdicts = data.get("verdicts", [])[:len(claims)]
    supported = sum(1 for v in verdicts if v.get("supported") is True)
    faithfulness = supported / len(claims)     # a missing verdict counts as unsupported
    addresses = str(data.get("addresses_question", "no")).lower()
    return {"declined": False, "claims": claims, "verdicts": verdicts,
            "faithfulness": round(faithfulness, 3), "addresses_question": addresses,
            "grade": to_grade(faithfulness, addresses)}


def to_grade(faithfulness, addresses):
    """
    The judge's scores -> the same scale you graded with.
      correct: every claim supported AND it answers the question
      partly:  mostly supported (>= half), or only partly answers the question
      wrong:   mostly unsupported, or doesn't answer the question
    """
    if faithfulness < 0.5 or addresses == "no":
        return "wrong"
    if faithfulness == 1 and addresses == "yes":
        return "correct"
    return "partly"


def claim_text(claims, verdict):
    """The judge refers to claims by number; turn that back into the claim's text."""
    try:
        return claims[int(verdict.get("claim")) - 1]
    except (TypeError, ValueError, IndexError):
        return str(verdict.get("claim"))


# ---------------- comparing with hand grades ----------------

GRADES = ["correct", "partly", "wrong", "declined"]


def normalize_grade(text, answer=""):
    text = (text or "").strip().lower()
    for g in GRADES:
        if text.startswith(g[:4]):
            return g
    if not text and is_decline(answer):
        return "declined"
    return None   # ungraded


def agreement_table(rows):
    graded = [r for r in rows if r["hand_grade"]]
    if not graded:
        return "No hand grades found, so there is nothing to compare yet.", None
    agree = sum(1 for r in graded if r["hand_grade"] == r["judge_grade"])
    lines = ["| your grade \\ judge | " + " | ".join(GRADES) + " |",
             "|---|" + "---|" * len(GRADES)]
    for hand in GRADES:
        counts = [sum(1 for r in graded if r["hand_grade"] == hand and r["judge_grade"] == j)
                  for j in GRADES]
        if any(counts):
            lines.append(f"| {hand} | " + " | ".join(map(str, counts)) + " |")
    return "\n".join(lines), agree / len(graded)


# ---------------- main ----------------

def rebuild_pages(retriever, row, method, offset):
    """
    The CSV stores the answer but not the page text the model saw. Retrieval is
    deterministic (same index, same cached expansion), so searching again gives the
    same pages. We check that against the CSV's retrieved_pages column.
    """
    from evaluate import EXPANSIONS, queries_for
    expansions = json.loads(EXPANSIONS.read_text()) if EXPANSIONS.exists() else {}
    question = row["question"]
    queries = queries_for(question, expansions.get(question, question), row["_strategy"])
    pages = group_by_page(retriever.search_many(queries, k=ANSWER_CHUNKS, mode=method), offset)
    expected = row.get("retrieved_pages", "").split()
    got = [str(p["printed_page"]) for p in pages]
    if expected and sorted(expected, key=int) != sorted(got, key=int):
        print(f"    note: pages differ from the CSV ({' '.join(expected)} vs {' '.join(got)}); "
              f"was the index rebuilt or a different --strategy used?")
    return pages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv", help="answers CSV from evaluate.py --answers (graded or not)")
    parser.add_argument("--method", default="hybrid", help="search method the answers used")
    parser.add_argument("--strategy", default="glued", help="query strategy the answers used")
    parser.add_argument("--offset", type=int, default=PAGE_OFFSET)
    parser.add_argument("--limit", type=int, help="only judge the first N answers")
    parser.add_argument("--judge-model", help="Gemini model for judging (default: same as .env)")
    args = parser.parse_args()

    if args.judge_model:   # judge with a different model than the one that answered
        if llm.PROVIDER == "ollama":
            llm.OLLAMA_MODEL = args.judge_model
        else:
            llm.GEMINI_MODEL = args.judge_model
    llm.set_rpm(REQUESTS_PER_MINUTE)
    from retriever import Retriever
    retriever = Retriever()

    with open(args.csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:args.limit]
    print(f"Judging {len(rows)} answers with {llm.model_name()}")

    out_rows = []
    for i, row in enumerate(rows, start=1):
        print(f"  ({i}/{len(rows)}) {row['question']}")
        row["_strategy"] = args.strategy
        pages = rebuild_pages(retriever, row, args.method, args.offset)
        try:
            result = judge_answer(row["question"], row["answer"], pages)
        except llm.RateLimitError as e:
            print(f"    stopping early: {e}\n    The results below cover only the "
                  f"{len(out_rows)} answers judged so far.")
            break
        except RuntimeError as e:
            print(f"    judge failed: {e}")
            continue
        hand = normalize_grade(row.get(GRADE_COLUMN) or row.get("grade"), row["answer"])
        out_rows.append({
            "question": row["question"],
            "hand_grade": hand or "",
            "judge_grade": result["grade"],
            "faithfulness": "" if result["faithfulness"] is None else result["faithfulness"],
            "addresses_question": result["addresses_question"] or "",
            "unsupported_claims": " | ".join(
                claim_text(result["claims"], v) for v in result["verdicts"]
                if not v.get("supported")),
            "reasons": " | ".join(str(v.get("reason", "")) for v in result["verdicts"]
                                  if not v.get("supported")),
        })
        time.sleep(1)   # free-tier rate limits

    scored = [float(r["faithfulness"]) for r in out_rows if r["faithfulness"] != ""]
    table, agreement = agreement_table(out_rows)
    judged_counts = ", ".join(f"{g} {sum(1 for r in out_rows if r['judge_grade'] == g)}"
                              for g in GRADES)
    summary = "\n".join([
        f"LLM judge results: {args.csv} ({len(out_rows)} answers, judge: {llm.model_name()})",
        "",
        f"- Average faithfulness (supported claims / all claims): "
        f"{sum(scored) / len(scored):.2f} over {len(scored)} answered questions" if scored
        else "- No answered questions to score",
        f"- Judge's grades: {judged_counts}",
        f"- Agreement with your hand grades: {agreement:.0%}" if agreement is not None else "",
        "",
        "Rows = your grade, columns = the judge's grade (the diagonal is agreement):",
        "",
        table,
    ])
    print("\n" + summary)
    (EVAL_DIR / "judge_results.md").write_text(summary + "\n")
    path = EVAL_DIR / "judge_per_question.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]) if out_rows else ["question"])
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\nSaved eval/judge_results.md and {path}")
    print("Read the disagreements in the CSV: each one is either a judge mistake or a "
          "grading mistake, and both are worth knowing about.")


if __name__ == "__main__":
    main()
