My retrieval vs. LlamaIndex on 37 answerable questions (same embedding model, same cached expansions, top 10 chunks)

| Method | Query strategy | mine Hit@3 | llamaindex-chunks Hit@3 | llamaindex-pdf Hit@3 | mine MRR | llamaindex-chunks MRR | llamaindex-pdf MRR |
|---|---|---|---|---|---|---|---|
| hybrid | glued | 76% | 73% | 78% | 0.65 | 0.57 | 0.65 |
| hybrid | none | 70% | 68% | 65% | 0.64 | 0.60 | 0.58 |
| keyword | none | 62% | 57% | 57% | 0.58 | 0.47 | 0.50 |
| semantic | none | 68% | 68% | 57% | 0.53 | 0.53 | 0.50 |
| hybrid | separate | 70% | 76% | 73% | 0.65 | 0.62 | 0.63 |
| hybrid | expanded | 68% | 68% | 70% | 0.57 | 0.55 | 0.57 |

Hit@3 by question type (hybrid + glued):

| Backend | math | text |
|---|---|---|
| mine | 76% | 75% |
| llamaindex-chunks | 76% | 69% |
| llamaindex-pdf | 71% | 88% |

| Backend | Chunks indexed | Avg time per search |
|---|---|---|
| mine | 1212 | 13 ms |
| llamaindex-chunks | 1212 | 14 ms |
| llamaindex-pdf | 1411 | 16 ms |
