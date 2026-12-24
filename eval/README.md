# eval

## Inputs
- `questions.jsonl`: 40 dev questions (37 answerable + 3 the book doesn't cover) and 20 held-out ones, with the correct printed pages.
- `expansions.json`: saved query expansions, so re-running is free and gives the same results.

## Dev and held-out questions
A question marked `"split": "test"` is held out: I didn't use it while building, so it shows how the system does on questions it wasn't tuned on. Questions without a `split` are dev questions. There are 20, written and labeled before any was run; their pages stay fixed after that.
- `python evaluate.py` uses dev questions only.
- `python evaluate.py --split test` uses held-out questions only, and scores one retrieval setup (hybrid + glued) instead of all 12. Picking the best of 12 on them would be tuning on them.
- `python evaluate.py --split all` runs both and reports them in separate tables, never averaged together.

Files from these runs end in `_test` or `_all`. Runs with `--limit` save to `trial/` (not in git).

If an answer run stops partway, run the same command again and it continues from the saved answers (`progress_*.jsonl`, not in git). If the settings, code or index changed in between, it stops and says so instead of mixing answers; `--restart` starts over.

## Current results (MiniLM embeddings, hybrid + glued)
- `retrieval_results.md` (+ `retrieval_per_question.csv`): Hit@1 / Hit@3 / MRR for 12 search setups.
- `answer_results.md`: automatic answer checks (invented citations, declining).
- `answers_for_grading.csv`, `grading_glued.csv`: answers and your hand grades (not in git: they contain book text).
- `framework_comparison.md` (+ `.csv`): my retrieval vs. LlamaIndex.

## experiments/
One-off comparisons. `python evaluate.py --tag NAME` writes new ones here.
- `retrieval_results_minilm.md`, `_bge.md`, `_bge_prefix.md`: embedding model test. Kept MiniLM (76% Hit@3 vs 70% / 73%).
- `answer_results_none.md`: answers without query expansion (`grading_none.csv` holds its hand grades).

Not in git, written by later runs: `judge_per_question.csv`, `answers_for_grading_agent.csv`.
