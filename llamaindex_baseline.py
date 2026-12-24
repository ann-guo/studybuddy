"""
step 11: the same search, built with LlamaIndex, measured with the same evaluation

question: would a framework do as well as my hand-built retrieval?
LlamaIndex gives ready-made parts for every step of my pipeline:

    my code                              LlamaIndex
    ingest.py (math-aware extraction)    PyMuPDFReader + SentenceSplitter
    Chroma + all-MiniLM-L6-v2            VectorStoreIndex + HuggingFaceEmbedding (same model)
    retriever.py keyword (rank-bm25)     BM25Retriever (bm25s, with stemming)
    retriever.py hybrid (RRF, k=60)      QueryFusionRetriever, mode "reciprocal_rerank" (k=60)

two LlamaIndex versions are compared with mine:
  llamaindex-pdf     LlamaIndex all the way: its own PDF reader and chunking
  llamaindex-chunks  LlamaIndex search over MY chunks (from ingest.py)

so the table answers two separate questions:
  mine vs llamaindex-chunks          -> does my search code beat the framework's?
  llamaindex-chunks vs llamaindex-pdf -> does my math-aware extraction matter?
                                        (look at the math column)

every version goes through the same harness (evaluate.py): same questions, same
cached query expansions, same Hit@1 / Hit@3 / MRR. no LLM calls are needed.

run:
    python llamaindex_baseline.py               # builds both indexes once (a few minutes), then compares
    python llamaindex_baseline.py --rebuild     # rebuild the LlamaIndex indexes (after re-running ingest.py)

writes eval/framework_comparison.md and eval/framework_per_question.csv.
the indexes are saved in llamaindex_storage/ (contains book text: keep it out of git).
"""

import argparse
import json
import time
from pathlib import Path

from llama_index.core import Settings, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.core.llms import MockLLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.core.schema import TextNode
from llama_index.retrievers.bm25 import BM25Retriever

CHUNKS_FILE = Path("data/chunks.jsonl")
INFO_FILE = Path("data/index_info.json")
STORAGE = Path("llamaindex_storage")
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"   # same model as my pipeline
CANDIDATES = 20    # results each method contributes before fusing (same as retriever.py)
RRF_K = 60

# My chunks are 200 words with 40 overlapping. SentenceSplitter counts tokens
# (about 1.3 per word in English), so these sizes are the closest match.
CHUNK_TOKENS = 260
OVERLAP_TOKENS = 52

# LlamaIndex would otherwise fall back to OpenAI for anything needing an LLM.
# Retrieval needs none, so make that explicit.
Settings.llm = MockLLM()


def default_embed_model():
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    return HuggingFaceEmbedding(model_name=EMBED_MODEL, normalize=True)


# ---------------- building nodes (LlamaIndex's word for chunks) ----------------

def nodes_from_my_chunks():
    """My extraction and chunking (ingest.py), wrapped as LlamaIndex nodes."""
    nodes = []
    for line in CHUNKS_FILE.open():
        c = json.loads(line)
        nodes.append(TextNode(
            id_=c["id"],
            text=c.get("search_text", c["text"]),   # what my pipeline searches on
            metadata={"page": c["page"]},
            # don't let "page: 59" leak into the text being embedded or keyword-searched
            excluded_embed_metadata_keys=["page"], excluded_llm_metadata_keys=["page"],
        ))
    return nodes


def nodes_from_pdf():
    """LlamaIndex's own PDF reader and splitter, on the same page range I indexed."""
    from llama_index.readers.file import PyMuPDFReader
    info = json.loads(INFO_FILE.read_text())
    first, last = 1, None
    if info.get("pages"):
        first, last = (int(x) for x in info["pages"].split("-"))
    docs = []
    for doc in PyMuPDFReader().load_data(info["pdf"]):
        page = int(doc.metadata["source"])            # 1-based PDF page, like mine
        if page < first or (last and page > last):
            continue
        text = doc.text.decode("utf-8") if isinstance(doc.text, bytes) else doc.text
        doc.set_content(text)
        doc.metadata = {"page": page}
        doc.excluded_embed_metadata_keys = ["page"]
        doc.excluded_llm_metadata_keys = ["page"]
        docs.append(doc)
    splitter = SentenceSplitter(chunk_size=CHUNK_TOKENS, chunk_overlap=OVERLAP_TOKENS)
    return splitter.get_nodes_from_documents(docs)


SOURCES = {"chunks": nodes_from_my_chunks, "pdf": nodes_from_pdf}


# ---------------- the retriever ----------------

class LlamaIndexRetriever:
    """
    LlamaIndex search behind the same interface as retriever.Retriever, so
    evaluate.py (and answer.py, agent.py, api.py) can use either one unchanged.
    """

    def __init__(self, source="chunks", rebuild=False, embed_model=None, storage=STORAGE):
        start = time.perf_counter()
        embed_model = embed_model or default_embed_model()
        folder = Path(storage) / source
        if folder.exists() and not rebuild:
            index = load_index_from_storage(StorageContext.from_defaults(persist_dir=folder),
                                            embed_model=embed_model)
            nodes = list(index.docstore.docs.values())
        else:
            print(f"Building LlamaIndex index from {source} (embedding every chunk)...")
            nodes = SOURCES[source]()
            index = VectorStoreIndex(nodes, embed_model=embed_model, show_progress=True)
            index.storage_context.persist(persist_dir=folder)
        self.source = source
        self.n_nodes = len(nodes)
        self.vector = index.as_retriever(similarity_top_k=CANDIDATES)
        self.bm25 = BM25Retriever.from_defaults(nodes=nodes, similarity_top_k=CANDIDATES)
        self.hybrid = QueryFusionRetriever(
            [self.vector, self.bm25], mode="reciprocal_rerank",
            num_queries=1,               # 1 = no LLM-generated queries: expansion is done
            similarity_top_k=CANDIDATES,  # by my pipeline, the same for every version
            use_async=False, llm=Settings.llm)
        self.setup_seconds = time.perf_counter() - start

    def _ranked(self, query, mode):
        retriever = {"keyword": self.bm25, "semantic": self.vector, "hybrid": self.hybrid}[mode]
        return retriever.retrieve(query)

    def search_many(self, queries, k=3, mode="hybrid"):
        """Same contract as Retriever.search_many: several queries are merged with RRF."""
        rankings = [self._ranked(q, mode) for q in queries]
        if len(rankings) == 1:
            merged = rankings[0]
        else:
            scores, by_id = {}, {}
            for ranked in rankings:
                for rank, hit in enumerate(ranked, start=1):
                    scores[hit.node.node_id] = scores.get(hit.node.node_id, 0) + 1 / (RRF_K + rank)
                    by_id[hit.node.node_id] = hit
            merged = [by_id[i] for i in sorted(scores, key=scores.get, reverse=True)]
        return [{"id": hit.node.node_id, "page": hit.node.metadata["page"],
                 "score": hit.score, "text": hit.node.get_content(),
                 "keyword_rank": None, "semantic_rank": None}
                for hit in merged[:k]]


class Timed:
    """Wraps a retriever to measure the average time per search."""

    def __init__(self, retriever):
        self.retriever, self.calls, self.seconds = retriever, 0, 0.0

    def search_many(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return self.retriever.search_many(*args, **kwargs)
        finally:
            self.calls += 1
            self.seconds += time.perf_counter() - start


# ---------------- comparison ----------------

KEY_SETUPS = [("hybrid", "glued"), ("hybrid", "none"), ("keyword", "none"),
              ("semantic", "none"), ("hybrid", "separate"), ("hybrid", "expanded")]


def compare(backends, questions, expansions, offset):
    """backends: {name: retriever}. Runs evaluate.py's retrieval eval on each."""
    from evaluate import evaluate_retrieval
    results, per_question, types = {}, [], []
    for name, retriever in backends.items():
        print(f"\nEvaluating {name}...")
        timed = Timed(retriever)
        rows, pq, types = evaluate_retrieval(timed, questions, expansions, offset)
        results[name] = {"rows": {(r["method"], r["strategy"]): r for r in rows},
                         "ms_per_search": 1000 * timed.seconds / max(timed.calls, 1)}
        per_question += [{"backend": name, **r} for r in pq]

    names = list(results)
    head = ["Method", "Query strategy"] + [f"{n} Hit@3" for n in names] + \
           [f"{n} MRR" for n in names]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for method, strategy in KEY_SETUPS:
        cells = [method, strategy]
        cells += [f"{results[n]['rows'][(method, strategy)]['hit@3']:.0%}" for n in names]
        cells += [f"{results[n]['rows'][(method, strategy)]['mrr']:.2f}" for n in names]
        lines.append("| " + " | ".join(cells) + " |")

    by_type = ["", "Hit@3 by question type (hybrid + glued):", "",
               "| Backend | " + " | ".join(types) + " |", "|---|" + "---|" * len(types)]
    for n in names:
        row = results[n]["rows"][("hybrid", "glued")]
        by_type.append(f"| {n} | " + " | ".join(f"{row[f'hit@3 {t}']:.0%}" for t in types) + " |")

    speed = ["", "| Backend | Chunks indexed | Avg time per search |", "|---|---|---|"]
    for n in names:
        count = getattr(backends[n], "n_nodes", None) or len(getattr(backends[n], "chunks", []))
        speed.append(f"| {n} | {count} | {results[n]['ms_per_search']:.0f} ms |")
    return "\n".join(lines + by_type + speed), per_question


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="rebuild the LlamaIndex indexes")
    parser.add_argument("--only", choices=["chunks", "pdf"], help="just one LlamaIndex version")
    parser.add_argument("--skip-mine", action="store_true", help="don't re-run my retriever")
    args = parser.parse_args()

    from answer import PAGE_OFFSET
    from evaluate import EVAL_DIR, get_expansions, load_questions, write_csv
    questions = load_questions()
    expansions = get_expansions(questions)    # cached: the same expansions for every backend

    backends = {}
    if not args.skip_mine:
        from retriever import Retriever
        backends["mine"] = Retriever()
    embed_model = default_embed_model()       # load the model once, share it
    for source in ([args.only] if args.only else ["chunks", "pdf"]):
        backends[f"llamaindex-{source}"] = LlamaIndexRetriever(source, args.rebuild, embed_model)

    table, per_question = compare(backends, questions, expansions, PAGE_OFFSET)
    n = sum(1 for q in questions if q["pages"])
    print(f"\n{table}")
    (EVAL_DIR / "framework_comparison.md").write_text(
        f"My retrieval vs. LlamaIndex on {n} answerable questions "
        f"(same embedding model, same cached expansions, top 10 chunks)\n\n{table}\n")
    write_csv(EVAL_DIR / "framework_per_question.csv", per_question)
    print("\nSaved eval/framework_comparison.md and eval/framework_per_question.csv")


if __name__ == "__main__":
    main()
