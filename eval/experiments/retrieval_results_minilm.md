Retrieval results on 37 answerable questions (embeddings: all-MiniLM-L6-v2; expansion by gemini-3.5-flash-lite, top 10 chunks)

| Method | Query strategy | Hit@1 | Hit@3 | MRR | Hit@3 (math) | Hit@3 (text) |
|---|---|---|---|---|---|---|
| keyword | none | 46% | 62% | 0.58 | 71% | 50% |
| keyword | glued | 51% | 70% | 0.63 | 76% | 62% |
| keyword | separate | 46% | 70% | 0.59 | 76% | 62% |
| keyword | expanded | 46% | 68% | 0.58 | 67% | 69% |
| semantic | none | 38% | 68% | 0.53 | 71% | 62% |
| semantic | glued | 41% | 76% | 0.57 | 76% | 75% |
| semantic | separate | 41% | 70% | 0.57 | 76% | 62% |
| semantic | expanded | 38% | 62% | 0.52 | 67% | 56% |
| hybrid | none | 54% | 70% | 0.65 | 76% | 62% |
| **hybrid** | **glued** | **51%** | **76%** | **0.65** | **76%** | **75%** |
| hybrid | separate | 54% | 70% | 0.65 | 76% | 62% |
| hybrid | expanded | 41% | 68% | 0.57 | 67% | 69% |
