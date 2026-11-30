"""
studyBuddy web ui

run:
    streamlit run app.py
then open the link it prints (usually http://localhost:8501)
Ollama must be running for answers; search works without it
"""

import streamlit as st

from answer import COMBINE_MODES, PAGE_OFFSET, answer
from llm import PROVIDER, model_name
from retriever import Retriever

st.set_page_config(page_title="StudyBuddy", page_icon="📘", layout="wide")


@st.cache_resource(show_spinner="Loading the textbook index...")
def load_retriever():
    # Loaded once and reused for every question (loading the model is the slow part).
    return Retriever()


def show_results(results, offset):
    if not results:
        st.info("No matches.")
        return
    for rank, r in enumerate(results, start=1):
        printed = r["page"] - offset
        kw = r["keyword_rank"] or "–"
        sem = r["semantic_rank"] or "–"
        label = f"#{rank} · p. {printed} (PDF {r['page']}) · keyword #{kw} · semantic #{sem}"
        with st.expander(label, expanded=False):
            st.write(r["text"])


# ---- sidebar: settings ----
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Search method", ["hybrid", "keyword", "semantic"])
    k = st.slider("Chunks to retrieve", 1, 10, 4)
    expand = st.checkbox("Expand query with the LLM", value=True,
                         help='Spells out abbreviations before searching, e.g. "DFA" -> "deterministic finite automaton"')
    combine = st.selectbox("Use the expansion by", COMBINE_MODES, disabled=not expand,
                           help="separate: search both versions, merge rankings · "
                                "glued: one combined search · expanded: expansion only")
    compare = st.checkbox("Compare search methods (no answer)")
    offset = st.number_input("Page offset (printed = PDF − offset)", value=PAGE_OFFSET, step=1)
    st.caption(f"Answering with **{PROVIDER}: {model_name()}** (set LLM_PROVIDER in .env, "
               "then restart the app)")

# ---- main area ----
st.title("📘 StudyBuddy")
st.caption("Ask a question about your textbook. Answers cite the pages they come from.")

query = st.text_input("Ask a question", placeholder="e.g. what is a DFA?")

if query:
    retriever = load_retriever()

    if compare:
        cols = st.columns(3)
        for col, m in zip(cols, ["keyword", "semantic", "hybrid"]):
            with col:
                st.subheader(m.capitalize())
                show_results(retriever.search(query, k, m), offset)
    else:
        try:
            with st.spinner("Reading the textbook..."):
                out = answer(query, retriever, k=k, mode=mode, expand=expand, offset=offset,
                             combine=combine)
            st.markdown("### Answer")
            st.markdown(out["answer"])
            if out["searched"] != [query]:
                st.caption("Searched for: " + "  +  ".join(f'"{q}"' for q in out["searched"]))
            results = out["results"]
        except RuntimeError as e:
            st.error(f"Couldn't generate an answer: {e}  \nShowing search results only.")
            results = retriever.search(query, k, mode)

        st.markdown("### Sources")
        st.caption("The exact textbook text the answer was based on. Check it against the answer.")
        show_results(results, offset)