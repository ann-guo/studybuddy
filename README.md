# StudyBuddy: a RAG tutor for a math-heavy textbook

StudyBuddy answers questions about a theory-of-computation textbook (Sipser, *Introduction to the Theory of Computation*, 3rd ed.) and cites the page every claim comes from. It runs on a laptop: hybrid search over the book, then an LLM that may only answer from the pages it retrieved.

I built it to learn retrieval-augmented generation (RAG) end to end, and chose a math-heavy textbook on purpose: symbols and formal definitions are where text-only RAG breaks, so they make the failure modes easy to see and measure.

**Scope:** text and math questions. Questions whose answer exists only inside a figure (state diagrams) are out of scope for this version; the figures themselves are not read.

> **The textbook is not included.** It is copyrighted, so the PDF, extracted text, and index are gitignored. To run StudyBuddy, supply your own copy (see [Running it](#running-it)).

## Example

**Question:** what are the three conditions of the pumping lemma for regular languages?

**Answer:** If *A* is a regular language, any string *s* in *A* of length at least *p* may be divided into three pieces, *s = xyz*, satisfying:
1. for each *i* ≥ 0, *xy<sup>i</sup>z* ∈ *A* [p. 78]
2. |*y*| > 0 [p. 78]
3. |*xy*| ≤ *p* [p. 78]

Every claim is cited, the qualifier "for each *i* ≥ 0" is kept, and the exponent in *xy<sup>i</sup>z* survives, which took a dedicated fix: superscripts and subscripts are detected from font size and position during extraction.

## How it works

```
question
  → (optional) query expansion        LLM spells out abbreviations: "DFA" → "deterministic finite automaton"
  → hybrid search                      BM25 keyword search + embedding search, merged with Reciprocal Rank Fusion
  → group chunks by page
  → LLM answers from those pages only  cites [p. N], keeps every condition, or says "I couldn't find this"
  → answer + the exact source text, so the reader can check it
```

On top of that pipeline:

- **Structured answers.** With `--structured` (and in the API), the answer comes back as JSON with a short exact quote for every citation, and plain code checks that each quote really appears on the page it cites.
- **A self-correcting agent** (`agent.py`, LangGraph). It drafts an answer, verifies the citations and quotes, and if the check fails, rewrites the search query and tries again (up to 2 retries). If it still can't verify an answer, it declines instead of showing an unverified one.
- **An API** (`api.py`, FastAPI): `/ask` for the pipeline, `/agent` for the agent, and `/agent/stream`, which streams each agent step as it happens. Requests are validated, LLM failures return a 502, and responses carry page numbers and short quotes, never the book's text.
- **Automatic grading** (`judge.py`). An LLM judge splits each answer into claims and checks each one against the retrieved pages (the idea behind RAGAS "faithfulness"). It is measured against my hand grades before I trust it.

| Step | File | Tools |
| --- | --- | --- |
| PDF → text with math preserved → 200-word overlapping chunks | `ingest.py` | PyMuPDF |
| Embeddings + vector store | `ingest.py` | sentence-transformers (all-MiniLM-L6-v2), Chroma |
| Keyword + embedding search, merged with RRF | `retriever.py` | rank-bm25 |
| Query expansion, cited answers | `answer.py` | |
| LLM calls (swappable provider) | `llm.py` | Gemini API or a local model via Ollama |
| Settings: embedding model, query prefix | `config.py` | |
| Quote and citation checks (no LLM) | `checks.py` | |
| Self-correcting agent | `agent.py` | LangGraph |
| Web API with streaming | `api.py` | FastAPI, uvicorn |
| Web UI | `app.py` | Streamlit |
| Evaluation | `evaluate.py` | |
| LLM judge (faithfulness) | `judge.py` | |
| Same retrieval built with a framework, for comparison | `llamaindex_baseline.py` | LlamaIndex |

### Design decisions

- **Hybrid search.** Keyword search (BM25) is good at exact labels like "Example 1.38" or "Theorem 1.70"; embedding search is good at paraphrases. Their scores are on different scales, so I merge their *rankings* with Reciprocal Rank Fusion rather than adding scores.
- **Two versions of each chunk.** Search uses plain text; the LLM reads text with superscripts and subscripts marked as `^{ }` and `_{ }`. This keeps the math readable (`xy^{i}z` instead of `xyiz`) without changing retrieval.
- **Answer only from retrieved pages.** The prompt requires a page citation for every claim, keeping the book's qualifiers ("exactly one", "for each"), and saying "I couldn't find this" instead of guessing.
- **Swappable LLM.** One function in `llm.py` talks to either Gemini (better answers) or a local Ollama model (free, private, runs offline). Calls use plain HTTP, with retries and exponential backoff for "server busy" errors.
- **Verification is code, not another LLM call.** The agent's check (is every quote word for word on the page it cites, and is every cited page one it was shown) is deterministic, fast and free, so retrying costs only the extra search and draft.
- **LangGraph for orchestration only.** The agent's nodes are my own retrieval, prompt and LLM functions; LangGraph only runs the loop and carries the state between steps. I didn't use LangChain's components because the existing parts were already tested.
- **Benchmark a framework before adopting it.** `llamaindex_baseline.py` rebuilds the retrieval with LlamaIndex (once with its own PDF reader, once on my extracted chunks) and runs it through the same evaluation. If they tie, the framework wins, because less custom code is easier to maintain.
- **Fits an 8 GB laptop.** A 4,096-token context window (prompts need about 1,500) and unloading the local model after 2 minutes keep memory use down.

## Folder layout

```
*.py            the system (see the table above)
eval/           test questions and current results (eval/README.md explains each file)
eval/experiments/  one-off comparisons, e.g. embedding models
archive/        old files kept for reference, unused by the code
data/, chroma_db/, llamaindex_storage/   the book and its indexes (not in git)
```

## Running it

Requirements: Python 3.10+, your own PDF of the textbook, and either a Gemini API key or [Ollama](https://ollama.com).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Create `.env` (gitignored):
```
LLM_PROVIDER=gemini          # or: ollama
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-3.5-flash-lite
OLLAMA_MODEL=llama3.2:3b     # if using ollama: run `ollama pull llama3.2:3b` first
```

Index the book (skip the front matter and index pages):
```bash
python ingest.py data/sipser.pdf --pages 15-420 --page-offset 24
```

Use it:
```bash
streamlit run app.py                                  # web UI
python answer.py "what is a DFA"                      # one answer in the terminal
python retriever.py "pumping lemma" --mode compare    # compare search methods
python evaluate.py                                    # retrieval evaluation
python evaluate.py --answers                          # + answer checks
python answer.py "what is a DFA" --structured         # JSON answer, quotes checked
python agent.py "what is a DFA"                       # the agent, step by step
uvicorn api:app --reload                              # API; try it at http://127.0.0.1:8000/docs
python evaluate.py --answers --agent --judge --skip-retrieval --limit 5   # trial run, saved to eval/trial/
python evaluate.py --answers --agent --judge --skip-retrieval   # pipeline vs. agent, judged
python evaluate.py --split test                       # held-out questions only (see eval/README.md)
python judge.py eval/answers_for_grading.csv          # judge vs. your hand grades

EMBED_MODEL=BAAI/bge-small-en-v1.5 python evaluate.py --tag bge   # try another embedding model (build its index first)

python -m pip install -r requirements-llamaindex.txt  # only for the framework comparison
python llamaindex_baseline.py                         # my retrieval vs. LlamaIndex
```

`--page-offset` converts PDF page numbers to the book's printed page numbers in citations (24 for Sipser). For another book, open the PDF at printed page 1: the offset is its PDF page number minus 1. Any textbook PDF with a real text layer works; re-running `ingest.py` replaces the previous book.