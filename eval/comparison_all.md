Pipeline vs. agent on 40 dev questions, 20 held-out questions (gemini-3.5-flash-lite)

## Dev questions (40)

| Metric | pipeline (hybrid + glued) | agent |
|---|---|---|
| Answerable questions | 37 | 37 |
| Correct page was retrieved | 78% (29/37) | 81% (30/37) |
| ...when it was: answered (didn't decline) | 26/29 | 30/30 |
| ...when it wasn't: declined instead of guessing | 6/8 | 3/7 |
| Answer cites a correct page | 70% | 78% |
| Answer cites a page it was never shown (invented) | 0% | 0% |
| Answered without any citation | 0% | 0% |
| Correctly declined questions the book doesn't cover | 3/3 | 3/3 |
| Median time per question | 1.4 s | 4.3 s |
| Slowest question | 5.3 s | 15.0 s |
| Searches per question (average) | 1.0 | 1.3 |
| Judge: correct | 23 | 30 |
| Judge: partly | 3 | 4 |
| Judge: wrong | 0 | 0 |
| Judge: declined | 12 | 6 |
| Judge: average faithfulness | 0.97 | 0.98 |

## Held-out questions (20)

| Metric | pipeline (hybrid + glued) | agent |
|---|---|---|
| Answerable questions | 20 | 20 |
| Correct page was retrieved | 90% (18/20) | 90% (18/20) |
| ...when it was: answered (didn't decline) | 18/18 | 18/18 |
| ...when it wasn't: declined instead of guessing | 1/2 | 1/2 |
| Answer cites a correct page | 90% | 85% |
| Answer cites a page it was never shown (invented) | 0% | 0% |
| Answered without any citation | 0% | 0% |
| Median time per question | 2.5 s | 4.9 s |
| Slowest question | 4.7 s | 26.2 s |
| Searches per question (average) | 1.0 | 1.2 |
| Judge: correct | 19 | 19 |
| Judge: partly | 0 | 0 |
| Judge: wrong | 0 | 0 |
| Judge: declined | 1 | 1 |
| Judge: average faithfulness | 1.00 | 1.00 |

Note: the agent can see up to 6 pages across its searches; the pipeline sees the pages from 4 chunks. The agent also expands each question itself (not from the cache), so its first search can differ from the pipeline's, and its time includes that LLM call while the pipeline's doesn't.
