# Retrieval evaluation (MedQuAD, in-corpus subsets)

Questions: 300 {'3_GHR_QA': 250, '4_MPlus_Health_Topics_QA': 50}

| Config | Hit@1 | Hit@3 | Hit@5 | Hit@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| bm25 | 0.880 | 0.963 | 0.980 | 0.980 | 0.925 | 0.2 |
| dense | 0.967 | 0.997 | 0.997 | 0.997 | 0.981 | 9.2 |
| hybrid_rrf | 0.937 | 0.987 | 0.993 | 0.993 | 0.963 | 8.0 |
| hybrid_rrf+rerank | 0.923 | 0.997 | 1.000 | 1.000 | 0.960 | 811.0 |

## Evidence-gate calibration (reranker top score)

- Answerable questions: p05=0.2709, p10=0.4556, median=0.9784
- Unanswerable questions (n=20): median=0.003, p90=0.3806, max=0.992
- Threshold 0.1: blocks 0.3% of answerable, lets through 20.0% of unanswerable

## Hit@1 by question type

| qtype | bm25 | dense | hybrid_rrf | hybrid_rrf+rerank |
|---|---|---|---|---|
| frequency | 0.920 | 1.000 | 0.960 | 0.960 |
| genetic changes | 0.920 | 0.920 | 0.940 | 0.960 |
| information | 0.760 | 0.980 | 0.870 | 0.970 |
| inheritance | 0.960 | 0.980 | 1.000 | 1.000 |
| treatment | 0.960 | 0.940 | 0.980 | 0.680 |
