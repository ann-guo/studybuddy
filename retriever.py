"""
step 2: hybrid search = keyword search (BM25) + embedding search, merged with
reciprocal rank fusion (RRF).

Run:
    python retriever.py "what is a DFA"                    # hybrid (default)
    python retriever.py "pumping lemma" --mode keyword
    python retriever.py "pumping lemma" --mode semantic
    python retriever.py "Example 1.38" --mode compare      # all three side by side
"""

import argparse
import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from config import DB_DIR, EMBED_MODEL, QUERY_PREFIX, collection_name   # shared with ingest.py
COLLECTION = collection_name()
CHUNKS_FILE = Path("data/chunks.jsonl")

RRF_K = 60          # standard constant from the original RRF paper
CANDIDATES = 20     # how many results each method contributes before merging

# Very common words carry no information for keyword search.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "be", "of", "to", "in", "on", "for",
    "and", "or", "what", "how", "why", "does", "do", "it", "that", "this",
    "with", "as", "by", "at", "from", "can", "which", "i", "me", "about",
}


def tokenize(text):
    """
    Lowercase words for BM25. \\w also matches Greek letters, so Σ and δ survive.
    "What is the DFA δ?" -> ["dfa", "δ"]
    """
    # Drop math markup characters first, the same way the indexed text was flattened,
    # so a query like "E_DFA" becomes "edfa" and matches the book's "EDFA".
    text = re.sub(r"[_^{}]", "", text)
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


class Retriever:
    """Loads everything once, so the web app in step 4 can reuse it for every question."""

    def __init__(self):
        self.chunks = [json.loads(line) for line in CHUNKS_FILE.open()]
        self.by_id = {c["id"]: c for c in self.chunks}
        # Search the plain text; older indexes without "search_text" still work.
        self.bm25 = BM25Okapi([tokenize(c.get("search_text", c["text"])) for c in self.chunks])
        self.model = SentenceTransformer(EMBED_MODEL)
        try:
            self.collection = chromadb.PersistentClient(path=DB_DIR).get_collection(COLLECTION)
        except Exception as e:
            raise SystemExit(f"No index for {EMBED_MODEL} yet. Build it first:\n"
                             f"  EMBED_MODEL={EMBED_MODEL} python ingest.py <pdf> --pages ... "
                             f"--page-offset ...") from e

    # ---- the two building blocks ----

    def keyword(self, query, k=CANDIDATES):
        """Return [(chunk_id, bm25_score)], best first."""
        scores = self.bm25.get_scores(tokenize(query))
        best = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [(self.chunks[i]["id"], float(scores[i])) for i in best if scores[i] > 0]

    def semantic(self, query, k=CANDIDATES):
        """Return [(chunk_id, cosine_similarity)], best first."""
        q_vec = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True).tolist()
        res = self.collection.query(query_embeddings=q_vec, n_results=k)
        return [(cid, 1 - d) for cid, d in zip(res["ids"][0], res["distances"][0])]

    # ---- merging ----

    @staticmethod
    def rrf(*ranked_lists, k=RRF_K):
        """
        Reciprocal Rank Fusion: each list gives a chunk 1 / (k + rank) points.
        Uses ranks, not raw scores, because BM25 (e.g. 12.4) and cosine (e.g. 0.78)
        are on different scales.
        """
        scores = {}
        for ranked in ranked_lists:
            for rank, (cid, _) in enumerate(ranked, start=1):
                scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def _ranked(self, query, mode):
        """One query -> (merged ranking, keyword ranking, semantic ranking)."""
        kw = self.keyword(query) if mode in ("keyword", "hybrid") else []
        sem = self.semantic(query) if mode in ("semantic", "hybrid") else []
        if mode == "keyword":
            return kw, kw, sem
        if mode == "semantic":
            return sem, kw, sem
        return self.rrf(kw, sem), kw, sem

    def search(self, query, k=3, mode="hybrid"):
        """
        mode: "keyword", "semantic" or "hybrid".
        Returns a list of dicts: id, page, score, text, and each method's rank
        (handy for debugging and for the evaluation).
        """
        return self.search_many([query], k, mode)

    def search_many(self, queries, k=3, mode="hybrid"):
        """
        Search several versions of a question SEPARATELY, then merge their rankings with RRF.

        This only merges when it gets more than one query (the "separate" strategy).
        The default strategy, "glued", joins the question and its expansion into ONE
        query before calling this, so no merging across queries happens. I expected
        separate to win (extra words could dilute a glued search), but on the 37 test
        questions glued did better: hybrid Hit@3 76% vs 70%, with the same MRR (0.65).
        """
        rankings, kw_rank, sem_rank = [], {}, {}
        for query in queries:
            ranked, kw, sem = self._ranked(query, mode)
            rankings.append(ranked)
            # For display: the best rank each chunk got from each method, across queries.
            for r, (cid, _) in enumerate(kw, start=1):
                kw_rank[cid] = min(r, kw_rank.get(cid, r))
            for r, (cid, _) in enumerate(sem, start=1):
                sem_rank[cid] = min(r, sem_rank.get(cid, r))
        merged = rankings[0] if len(rankings) == 1 else self.rrf(*rankings)

        results = []
        for cid, score in merged[:k]:
            c = self.by_id[cid]
            results.append({
                "id": cid, "page": c["page"], "score": score, "text": c["text"],
                "keyword_rank": kw_rank.get(cid), "semantic_rank": sem_rank.get(cid),
            })
        return results


def show(results, title):
    print(f"\n===== {title} =====")
    for rank, r in enumerate(results, start=1):
        ranks = f"kw#{r['keyword_rank'] or '-'} sem#{r['semantic_rank'] or '-'}"
        print(f"\n#{rank}  page {r['page']}  score {r['score']:.4f}  ({ranks})")
        print(r["text"][:250] + ("..." if len(r["text"]) > 250 else ""))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--mode", default="hybrid",
                        choices=["keyword", "semantic", "hybrid", "compare"])
    parser.add_argument("--also", action="append", default=[],
                        help='another version of the query to search separately and merge, '
                             'e.g. --also "deterministic finite automaton"')
    args = parser.parse_args()

    retriever = Retriever()
    queries = [args.query] + args.also
    modes = ["keyword", "semantic", "hybrid"] if args.mode == "compare" else [args.mode]
    for mode in modes:
        show(retriever.search_many(queries, args.k, mode), mode.upper())


if __name__ == "__main__":
    main()