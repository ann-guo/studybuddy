"""
step 10: StudyBuddy as a web API (FastAPI)

the streamlit app is for a person clicking around; an API is how other programs
(a website, a mobile app, a test script) use the system. every response is JSON
with a fixed shape, inputs are validated, and errors come back as proper HTTP codes.

endpoints:
    GET  /health              is it up? which model? how many chunks are indexed?
    POST /ask                 the plain pipeline (one search, one answer)
    POST /agent               the self-correcting agent, full result at the end
    GET  /agent/stream?question=...
                              the agent, streamed: each step (retrieve, draft, verify,
                              rewrite...) arrives as it happens (server-sent events)

run:
    uvicorn api:app --reload
then open http://127.0.0.1:8000/docs to try every endpoint in the browser.

responses never include the book's text, only page numbers and the short quotes
the model cited, so the API doesn't hand out the copyrighted book.
"""

import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

import llm
from agent import MAX_RETRIES, run_agent, stream_agent
from answer import COMBINE_MODES, PAGE_OFFSET, answer

state = {}   # holds the retriever, loaded once at startup (loading takes seconds)


@asynccontextmanager
async def lifespan(app):
    from retriever import Retriever
    state["retriever"] = Retriever()
    yield
    state.clear()


app = FastAPI(title="StudyBuddy API", version="1.0",
              description="Answers questions about the textbook with page citations.",
              lifespan=lifespan)


# ---------------- request and response shapes ----------------
# Pydantic checks every request against these and rejects bad input with a 422,
# and /docs is generated from them.

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["what is a DFA"])
    k: int = Field(4, ge=1, le=10, description="chunks to retrieve")
    expand: bool = Field(True, description="rewrite the question into a better search first")
    combine: str = Field("glued", description=f"one of {COMBINE_MODES}")
    structured: bool = Field(True, description="ask for a quote per citation and verify it")


class AgentRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500, examples=["what is a DFA"])
    max_retries: int = Field(MAX_RETRIES, ge=0, le=4)


class Citation(BaseModel):
    page: int | None = None
    quote: str = ""
    verified: bool


class AskResponse(BaseModel):
    answer: str
    declined: bool
    pages: list[int]                 # printed pages the model was shown, best first
    cited_pages: list[int]
    invented_pages: list[int]        # cited but never shown: should always be empty
    citations: list[Citation]
    searched: list[str]
    timings_ms: dict[str, int]
    model: str


class AgentResponse(BaseModel):
    status: str                      # "answered" or "declined"
    answer: str
    pages: list[int]
    citations: list[Citation]
    searches: int
    steps: list[dict]
    ms: int
    model: str


# ---------------- endpoints ----------------

@app.get("/health")
def health():
    retriever = state.get("retriever")
    return {"status": "ok" if retriever else "loading",
            "provider": llm.PROVIDER, "model": llm.model_name(),
            "chunks": len(getattr(retriever, "chunks", []) or [])}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if req.combine not in COMBINE_MODES:
        raise HTTPException(422, f"combine must be one of {COMBINE_MODES}")
    try:
        out = answer(req.question, state["retriever"], k=req.k, expand=req.expand,
                     offset=PAGE_OFFSET, combine=req.combine, structured=req.structured)
    except RuntimeError as e:          # the LLM provider failed (rate limit, outage, bad key)
        raise HTTPException(502, f"Language model error: {e}")
    report = out["checks"]
    return AskResponse(
        answer=out["answer"], declined=report["declined"],
        pages=[p["printed_page"] for p in out["pages"]],
        cited_pages=report["cited_pages"], invented_pages=report["invented_pages"],
        citations=[_citation(c) for c in report["citations"]],
        searched=out["searched"], timings_ms=out["timings"], model=llm.model_name())


@app.post("/agent", response_model=AgentResponse)
def agent(req: AgentRequest):
    try:
        result, steps = run_agent(req.question, state["retriever"],
                                  max_retries=req.max_retries, offset=PAGE_OFFSET)
    except RuntimeError as e:
        raise HTTPException(502, f"Language model error: {e}")
    return AgentResponse(
        status=result["status"], answer=result["answer"], pages=result["pages"],
        citations=[_citation(c) for c in result["citations"]],
        searches=result["searches"], steps=steps, ms=result["ms"], model=llm.model_name())


@app.get("/agent/stream")
def agent_stream(question: str = Query(min_length=3, max_length=500),
                 max_retries: int = Query(MAX_RETRIES, ge=0, le=4)):
    """
    Server-sent events: one "data: {...}" line per step, so a web page can show
    "searching... drafting... checking quotes..." while the agent works.
    The last event is {"step": "result", ...}; if the LLM fails, {"step": "error", ...}.
    """
    def events():
        try:
            for step in stream_agent(question, state["retriever"],
                                     max_retries=max_retries, offset=PAGE_OFFSET):
                yield f"data: {json.dumps(step, ensure_ascii=False)}\n\n"
        except RuntimeError as e:
            yield f"data: {json.dumps({'step': 'error', 'detail': str(e)})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache"})


@app.middleware("http")
async def add_timing_header(request, call_next):
    """Every response says how long it took, so slow requests are easy to spot."""
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Response-Time-ms"] = str(round((time.perf_counter() - start) * 1000))
    return response


def _citation(c):
    page = c.get("page")
    try:
        page = int(page) if page is not None else None
    except (TypeError, ValueError):
        page = None
    return Citation(page=page, quote=str(c.get("quote", "")), verified=bool(c.get("verified")))
