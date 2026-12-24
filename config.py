"""
embedding settings, shared by ingest.py and retriever.py so they can never disagree.

switch models without editing code (each model gets its own index, so both can exist):
    EMBED_MODEL=BAAI/bge-small-en-v1.5 python ingest.py data/sipser.pdf --pages 15-420 --page-offset 24
    EMBED_MODEL=BAAI/bge-small-en-v1.5 python evaluate.py --tag bge
with no EMBED_MODEL set, everything uses MiniLM, as before.
"""

import os
import re

from dotenv import load_dotenv

load_dotenv()

DEFAULT_MODEL = "all-MiniLM-L6-v2"
EMBED_MODEL = os.getenv("EMBED_MODEL", DEFAULT_MODEL)

# Some models are trained to expect an instruction in front of search queries
# (not in front of the chunks). BGE's makers recommend this one. Empty = none.
QUERY_PREFIX = os.getenv("EMBED_QUERY_PREFIX", "")
BGE_PREFIX = "Represent this sentence for searching relevant passages: "

DB_DIR = "chroma_db"


def collection_name(model=EMBED_MODEL):
    """MiniLM keeps the original name, so the existing index still works."""
    if model == DEFAULT_MODEL:
        return "textbook"
    return "textbook_" + re.sub(r"[^a-zA-Z0-9]+", "_", model.split("/")[-1]).strip("_").lower()
