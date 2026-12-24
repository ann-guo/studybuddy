Retrieval results on 37 answerable questions (embeddings: BAAI/bge-small-en-v1.5, query prefix "Represent this sentence for searching relevant passages:"; expansion by gemini-3.5-flash-lite, top 10 chunks)

| Method | Query strategy | Hit@1 | Hit@3 | MRR | Hit@3 (math) | Hit@3 (text) |
|---|---|---|---|---|---|---|
| keyword | none | 46% | 62% | 0.58 | 71% | 50% |
| keyword | glued | 51% | 70% | 0.63 | 76% | 62% |
| keyword | separate | 46% | 70% | 0.59 | 76% | 62% |
| keyword | expanded | 46% | 68% | 0.58 | 67% | 69% |
| semantic | none | 46% | 59% | 0.55 | 62% | 56% |
| semantic | glued | 54% | 65% | 0.64 | 67% | 62% |
| semantic | separate | 54% | 70% | 0.65 | 71% | 69% |
| semantic | expanded | 46% | 62% | 0.57 | 57% | 69% |
| hybrid | none | 49% | 73% | 0.60 | 81% | 62% |
| hybrid | glued | 57% | 73% | 0.66 | 76% | 69% |
| **hybrid** | **separate** | **59%** | **70%** | **0.69** | **71%** | **69%** |
| hybrid | expanded | 51% | 70% | 0.63 | 71% | 69% |
