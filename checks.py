"""
checks that need no LLM: are the citations and quotes in an answer real?

used by answer.py (structured answers), agent.py (the verify step) and evaluate.py.

    cited_pages("A DFA has one start state [p. 35].")  -> {35}
    verify_quotes(citations, pages)  -> marks each quote verified / not found
"""

import re
import unicodedata

DECLINE = "I couldn't find this in the retrieved pages."

def cited_pages(text):
    """
    Page numbers cited in an answer. Handles every format the model uses:
    [p. 35]   [p. 35, p. 36]   [pp. 35-36]
    (same logic as evaluate.py, which was checked by hand against real answers)
    """
    pages = set()
    for inside in re.findall(r"\[([^\[\]]+)\]", text or ""):
        if not re.search(r"\bpp?\.", inside):     # skip brackets that aren't citations, e.g. [0,1]
            continue
        for start, end in re.findall(r"(\d+)(?:\s*[-–]\s*(\d+))?", inside):
            first = int(start)
            last = int(end) if end else first
            pages.update(range(first, min(last, first + 10) + 1))
    return pages


def is_decline(text):
    return DECLINE.lower().rstrip(".") in (text or "").lower()


def normalize(text):
    """Make text comparable: same unicode forms, no ^{ } _{ } markers, lowercase, single spaces."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"[\^_]\{([^}]*)\}", r"\1", text)      # x^{2} -> x2, q_{0} -> q0
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", " ", text).strip().lower()


def verify_quotes(citations, pages):
    """
    citations: [{"page": 35, "quote": "..."}] from a structured answer
    pages:     the pages the model was shown (from answer.group_by_page)
    Adds "verified": True/False to each citation and returns them.

    A quote is verified only if it appears word for word (after normalize) on the
    page it cites. That catches the two failure modes we care about: a quote that
    was made up, and a real quote attached to the wrong page.
    """
    by_page = {p["printed_page"]: normalize(p["text"]) for p in pages}
    checked = []
    for c in citations or []:
        quote = normalize(str(c.get("quote", ""))).strip('"').rstrip(".")
        page_text = by_page.get(_as_int(c.get("page")))
        ok = bool(quote) and page_text is not None and quote in page_text
        checked.append({**c, "verified": ok})
    return checked


def citation_report(answer_text, citations, pages):
    """One summary used by the API, the agent and the evaluation."""
    shown = {p["printed_page"] for p in pages}
    cited = cited_pages(answer_text)
    checked = verify_quotes(citations, pages)
    return {
        "declined": is_decline(answer_text),
        "cited_pages": sorted(cited),
        "invented_pages": sorted(cited - shown),      # cited but never shown to the model
        "quotes_checked": len(checked),
        "quotes_verified": sum(c["verified"] for c in checked),
        "citations": checked,
    }


def _as_int(value):
    try:
        return int(re.findall(r"\d+", str(value))[0])
    except (IndexError, ValueError):
        return None
