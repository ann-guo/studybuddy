"""
Step 1b: Search the textbook by meaning (embedding search).

Run:
    python search.py "what is a p-value"
    python search.py "standard deviation formula" --k 5
"""

import argparse

import chromadb
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "all-MiniLM-L6-v2"   # must match ingest.py
DB_DIR = "chroma_db"
COLLECTION = "textbook"


def embedding_search(query, k=3):
    model = SentenceTransformer(EMBED_MODEL)
    q_vec = model.encode([query], normalize_embeddings=True).tolist()

    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(COLLECTION)
    res = collection.query(query_embeddings=q_vec, n_results=k)

    results = []
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        results.append({
            "page": meta["page"],
            "score": 1 - dist,   # cosine distance -> similarity (higher = closer)
            "text": doc,
        })
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args()

    for rank, r in enumerate(embedding_search(args.query, args.k), start=1):
        print(f"\n#{rank}  page {r['page']}  similarity {r['score']:.3f}")
        print(r["text"][:300] + ("..." if len(r["text"]) > 300 else ""))


if __name__ == "__main__":
    main()
