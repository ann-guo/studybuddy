Retrieval results on 37 answerable questions (embeddings: BAAI/bge-small-en-v1.5; expansion by gemini-3.5-flash-lite, top 10 chunks)

| Method | Query strategy | Hit@1 | Hit@3 | MRR | Hit@3 (math) | Hit@3 (text) |
|---|---|---|---|---|---|---|
| keyword | none | 46% | 62% | 0.58 | 71% | 50% |
| keyword | glued | 51% | 70% | 0.63 | 76% | 62% |
| keyword | separate | 46% | 70% | 0.59 | 76% | 62% |
| keyword | expanded | 46% | 68% | 0.58 | 67% | 69% |
| semantic | none | 51% | 65% | 0.58 | 67% | 62% |
| semantic | glued | 54% | 68% | 0.64 | 67% | 69% |
| semantic | separate | 51% | 65% | 0.60 | 57% | 75% |
| semantic | expanded | 43% | 54% | 0.51 | 52% | 56% |
| hybrid | none | 57% | 68% | 0.63 | 71% | 62% |
| **hybrid** | **glued** | **57%** | **70%** | **0.67** | **71%** | **69%** |
| hybrid | separate | 59% | 70% | 0.67 | 71% | 69% |
| hybrid | expanded | 49% | 59% | 0.58 | 52% | 69% |
