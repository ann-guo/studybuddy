"""
step 1a: ingest a textbook PDF

PDF  ->  page text (PyMuPDF)  ->  overlapping chunks (each remembers its page)
     ->  embeddings  ->  stored in a Chroma vector database

Run:
    python ingest.py data/sipser.pdf                 # whole book
    python ingest.py data/sipser.pdf --pages 15-420  # only PDF pages 15 to 420
    python ingest.py data/sipser.pdf --pages 15-420 --page-offset 24
        # --page-offset: printed page = PDF page - offset, so citations match the book.
        # Find it by opening the PDF at printed page 1: offset = (its PDF page number) - 1.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import chromadb
import pymupdf  # PyMuPDF: handles math symbols better than pypdf
from sentence_transformers import SentenceTransformer

# ---- Settings you can experiment with later (great for your README) ----
CHUNK_WORDS = 200      # how many words per chunk
OVERLAP_WORDS = 40     # words shared between neighboring chunks
# The embedding model is set in config.py (or EMBED_MODEL=... on the command line).
from config import DB_DIR, EMBED_MODEL, collection_name
COLLECTION = collection_name()
CHUNKS_FILE = Path("data/chunks.jsonl")    # saved copy, reused for BM25 in step 2
INFO_FILE = Path("data/index_info.json")   # remembers which PDF was indexed (for page images later)


def parse_range(text, n_pages):
    """'15-420' -> (15, 420). None -> whole book. Pages are 1-based, inclusive."""
    if not text:
        return 1, n_pages
    start, end = (int(x) for x in text.split("-"))
    if not (1 <= start <= end <= n_pages):
        raise SystemExit(f"--pages must be within 1-{n_pages}, got {text}")
    return start, end


def clean_text(text):
    """
    Fix PDF quirks that break keyword search.

    1. NFKC normalization turns typographic ligatures into plain letters:
       "ﬁnite" (one special 'ﬁ' character) -> "finite". Without this, searching
       for the word "finite" would never match.
    2. Re-join words split across lines: "ap- parent" -> "apparent".
    3. Remove invisible control characters some PDFs use for big brackets.
    4. Collapse messy whitespace.
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Some PDFs draw "≠" as a slash mark placed BEFORE "=" ("̸="), which Unicode
    # can't combine in that order. Put the slash after its symbol: ≠, ∉, ⊈ ...
    text = re.sub("̸\\s*(\\S)", lambda m: unicodedata.normalize("NFC", m.group(1) + "̸"), text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(\w)- (\w)", r"\1\2", text)
    return text.strip()


# ---- Math: keep superscripts and subscripts ----
#
# Plain text extraction flattens math:  x y^i z  ->  "xyiz",  q_0 -> "q0".
# PyMuPDF can also give every piece of text with its font size and baseline
# (the line letters sit on). A superscript is SMALLER and RAISED; a subscript is
# SMALLER and LOWERED. We mark them  x y^{i} z  and  q_{0},  so the LLM can read
# the math. Search still uses the flattened text (see flatten_scripts), so
# retrieval behaves exactly as before.

SMALLER = 0.85      # a script is under 85% of the line's main font size
SHIFT = 0.10        # ...and shifted up/down by over 10% of the main font size
SCRIPT_MARKUP = re.compile(r"[\^_]\{([^{}]*)\}")


def flatten_scripts(text):
    """x y^{i} z -> x y i z... exactly what plain extraction used to give: 'xy^{i}z' -> 'xyiz'."""
    return SCRIPT_MARKUP.sub(r"\1", text)


def _script_kind(span, main_size, baseline, raised_flag):
    """'^' for superscript, '_' for subscript, '' for normal text."""
    if not span["text"].strip() or span["size"] >= SMALLER * main_size:
        return ""
    shift = baseline - span["origin"][1]          # positive = raised (y grows downward)
    if raised_flag or shift > SHIFT * main_size:
        return "^"
    if shift < -SHIFT * main_size:
        return "_"
    return ""   # small but on the baseline (e.g. small caps): leave as is


def extract_page_text(page):
    """Page text with superscripts/subscripts marked as ^{...} and _{...}."""
    lines = []
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:          # 0 = text; skip images
            continue
        for line in block["lines"]:
            spans = line["spans"]
            if not spans:
                continue
            # The line's "main" size = the size most of its characters use.
            sizes = {}
            for s in spans:
                key = round(s["size"], 1)
                sizes[key] = sizes.get(key, 0) + len(s["text"].strip())
            main_size = max(sizes, key=sizes.get)
            base_ys = sorted(s["origin"][1] for s in spans if round(s["size"], 1) == main_size)
            baseline = base_ys[len(base_ys) // 2]

            out, open_kind = [], ""
            for s in spans:
                kind = _script_kind(s, main_size, baseline, s["flags"] & 1)
                text = s["text"]
                if kind and kind == open_kind:
                    out[-1] = out[-1][:-1] + text.strip() + "}"   # extend the same group: x_{i−1}
                elif kind:
                    lead = text[: len(text) - len(text.lstrip())]
                    out.append(f"{lead}{kind}{{{text.strip()}}}")
                else:
                    out.append(text)
                open_kind = kind
            lines.append("".join(out))
    return "\n".join(lines)


def read_pages(pdf_path, page_range=None):
    """Return (list of (page_number, text), total_pages). page_number = PDF page, starting at 1."""
    doc = pymupdf.open(pdf_path)
    start, end = parse_range(page_range, doc.page_count)
    pages = []
    for i in range(start, end + 1):
        text = clean_text(extract_page_text(doc[i - 1]))
        if text:
            pages.append((i, text))
    total = doc.page_count
    doc.close()
    return pages, total


def chunk_page(text, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """
    Split one page into overlapping word windows.

    Tiny example with size=4, overlap=1:
      "a b c d e f g"  ->  ["a b c d", "d e f g"]
    The overlap keeps a sentence that straddles a boundary from being cut in half
    with no chunk containing all of it.
    """
    words = text.split()
    if len(words) <= size:
        return [" ".join(words)]
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def build_chunks(pages):
    chunks = []
    for page_num, text in pages:
        for j, piece in enumerate(chunk_page(text)):
            chunks.append({
                "id": f"p{page_num}_c{j}",
                "page": page_num,
                "text": piece,                            # with ^{} _{}: shown to the LLM
                "search_text": flatten_scripts(piece),    # plain: used for searching
            })
    return chunks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf", help="path to the textbook PDF")
    parser.add_argument("--pages", help="PDF page range to index, e.g. 15-420 (default: all)")
    parser.add_argument("--page-offset", type=int, default=0,
                        help="printed page = PDF page - offset (default 0: cite PDF page numbers)")
    args = parser.parse_args()

    print(f"Reading {args.pdf} ...")
    pages, total = read_pages(args.pdf, args.pages)
    print(f"  {len(pages)} pages with text (book has {total} PDF pages)")

    chunks = build_chunks(pages)
    print(f"  {len(chunks)} chunks (~{CHUNK_WORDS} words each, {OVERLAP_WORDS} overlap)")

    CHUNKS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with CHUNKS_FILE.open("w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    INFO_FILE.write_text(json.dumps({
        "pdf": str(Path(args.pdf).resolve()),
        "pages": args.pages,
        "page_offset": args.page_offset,   # read by answer.py for citations
    }))
    print(f"  saved chunks to {CHUNKS_FILE}")

    print(f"Embedding with {EMBED_MODEL} (first run downloads the model) ...")
    model = SentenceTransformer(EMBED_MODEL)
    embeddings = model.encode(
        [c["search_text"] for c in chunks],
        batch_size=64,
        show_progress_bar=True,
        normalize_embeddings=True,   # makes cosine similarity behave nicely
    )

    print("Storing in Chroma ...")
    client = chromadb.PersistentClient(path=DB_DIR)
    # Start fresh each time so re-running doesn't create duplicates.
    if COLLECTION in [c.name for c in client.list_collections()]:
        client.delete_collection(COLLECTION)
    collection = client.create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})

    BATCH = 500
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i:i + BATCH]
        collection.add(
            ids=[c["id"] for c in batch],
            documents=[c["search_text"] for c in batch],
            metadatas=[{"page": c["page"]} for c in batch],
            embeddings=embeddings[i:i + BATCH].tolist(),
        )
    print(f"Done. {collection.count()} chunks stored in ./{DB_DIR} "
          f"(collection {COLLECTION}, model {EMBED_MODEL})")


if __name__ == "__main__":
    main()