# MedRAG — production-grade medical information assistant

MedRAG answers general health-knowledge questions from trusted, public-domain MedlinePlus content.
Every statement in an answer carries a citation to the exact source paragraph, and the system
abstains when the evidence is insufficient.

> **Scope.** Educational information only. MedRAG does not diagnose, interpret personal symptoms or
> results, or recommend medicines or doses, and it is not a substitute for a clinician.

## Architecture

```
MedlinePlus XML (health topics + Genetics)          MedQuAD (evaluation)
        │
        ▼
Ingestion: parse → clean → section-aware blocks → dedupe → content hash      (M1)
        │
        ▼
Chunking (whole paragraphs/lists, split at headings) + bge-small embeddings   (M2)
        │
        ▼
PostgreSQL: pgvector (HNSW) + full-text search (tsvector, GIN, IDF scoring)   (M2–M4)
        │
question ─► safety rules ─► query analysis (local LLM: triage + rewrite)
        │
        ▼
Hybrid retrieval: keyword + vector ─► RRF ─► bge-reranker ─► per-doc diversify (M4, M6)
        │
        ▼
Evidence gate (reranker score) ─► generation (Ollama · Qwen) with [n] citations  (M5)
        │
        ▼
Citation verification: invalid ids · coverage · word-overlap support · no citation → no answer
        │
        ▼
FastAPI (/v1/ask, /readyz, /metrics) ─► Streamlit UI                            (M8)
```

| Component | Choice |
|---|---|
| Language | Python 3.12 |
| API / UI | FastAPI / Streamlit |
| LLM | Ollama, `qwen3.5:4b` by default (`qwen3.5:9b` on bigger hosts) |
| Embeddings / reranker | `BAAI/bge-small-en-v1.5` / `BAAI/bge-reranker-base` |
| Store | PostgreSQL 17 + pgvector + full-text search |
| Observability | structured JSON logs, Prometheus metrics, per-request trace (Langfuse in M9) |
| Evaluation | MedQuAD retrieval ablation, LLM-judged answers, safety suite (RAGAS in M7) |
| Deployment | Docker Compose on AWS EC2 (free-tier eligible), CloudFormation, GitHub Actions |

## Milestones

| | Milestone | Status |
|---|---|---|
| M1 | Dataset ingestion | ✅ 3,832 documents (1,017 topics, 1,307 genetic conditions, 1,508 genes) |
| M2 | Chunking + embeddings | ✅ 8,223 chunks; incremental sync into pgvector |
| M3 | Vector retrieval | ✅ running on AWS |
| M4 | Hybrid retrieval (FTS + vector + RRF) | ✅ running on AWS |
| M5 | LLM integration (Ollama) | ✅ running on AWS |
| M6 | Reranking | ✅ running on AWS |
| M7 | Evaluation | 🟡 retrieval ablation (MedQuAD + 50-question hard set) with a CI quality gate, safety suite, LLM judge, all on GitHub Actions; RAGAS to add |
| M8 | FastAPI + Streamlit | ✅ running on AWS (password-protected UI) |
| M9 | Observability (Langfuse) | ⏳ |
| M10 | Docker + CI/CD | 🟡 Compose, CloudFormation, CI (lint, tests, image build, eval gate); CD to add |

### Early retrieval result (prototype index, 300 MedQuAD questions)

Measured on the first prototype (bm25s + embedded vector store, same embedding/reranker models), before
moving to Postgres; will be re-run on the Postgres stack.

| Config | Hit@1 | Hit@5 | MRR@10 |
|---|---|---|---|
| keyword only | 0.880 | 0.980 | 0.925 |
| dense only | 0.967 | 0.997 | 0.981 |
| hybrid RRF | 0.937 | 0.993 | 0.963 |
| hybrid RRF + rerank | 0.923 | 1.000 | 0.960 |

Findings that shape M7: MedQuAD questions are templated and name the condition ("What is (are) X?"),
which favours dense retrieval; a harder set with lay language, abbreviations (HbA1c) and spelling
variants (anaemia) is needed to judge hybrid search fairly. The reranker drops Hit@1 on
"treatment" questions because it often prefers the MedlinePlus topic page over the (also valid)
Genetics page, a labelling ambiguity the metric must handle. The evidence-gate threshold needs
calibration (20% of unanswerable questions passed at 0.10).

### Evaluation on GitHub Actions

`.github/workflows/eval.yml` builds the full knowledge base in a Postgres + pgvector service on a free
GitHub runner and runs the retrieval ablation on 100 MedQuAD questions plus the hard set
(`evals/hard_questions.yaml`: abbreviations, lay wording, British spellings, misspellings). The build
fails if the production pipeline drops below the floors in `evals/quality_gate.yaml`. The reranker
needs several seconds per question on a CPU runner, so a push run takes about 30-40 minutes. Run it
manually for the full 300 MedQuAD questions (~1.5 h), and tick **llm_suites** to add the safety suite
and LLM-judged answers (Qwen on Ollama, CPU). Results appear in the run's summary and as a
downloadable artifact.

## Run it on AWS (free tier, nothing installed on your computer)

AWS's free plan gives new accounts up to $200 in credits for up to 6 months and never charges on the
free plan. One `m7i-flex.large` (2 vCPU, 8 GB, free-tier eligible) runs the whole stack. A nightly
safety net terminates the instance (disk included) so a forgotten stack stops using credits; the Free
plan itself has a spend limit, so nothing is ever billed to a card.

1. **Create the AWS account** at <https://aws.amazon.com/free> and choose the **Free plan**.
   New (2026) accounts are AWS Builder ID "project" accounts limited to one Region: deploy in the
   Region the console opens in. Turn on MFA on the Builder ID (Profile → Security), and on GitHub if
   you sign in with GitHub. Do **not** "activate advanced features"; it ends the free spend limit.
2. **Publish this repository** on GitHub (public), so the instance can clone it.
3. In the AWS Console, open **CloudFormation → Create stack → Upload a template file** and choose
   `deploy/aws/medrag-ec2.yaml`. The defaults work (`RepoUrl` points at
   `https://github.com/Priyanshu-Bhattacharjee-Professional/Medical-RAG---Project-1.git`; set
   `AllowedCidr` to `x.x.x.x/32` if you also want to restrict access to one IP address).
4. Wait for the first boot (~30 min: Docker images, model download, ingestion and embedding).
   The stack's **Outputs** tab shows the UI URL, a browser-shell link (SSM Session Manager) and
   the command that prints the generated UI password.
5. **Delete the stack when you're done** (CloudFormation → Delete stack): nothing is billed until you
   create it again (~30 min). The instance is also terminated every night at 23:00 (Europe/Berlin)
   as a safety net; after that, delete and recreate the stack to use MedRAG again.

Useful commands in the browser shell (`cd /opt/medrag`):

```bash
docker compose ps                              # service health
docker compose logs -f api                     # JSON logs
docker compose run --rm jobs refresh           # re-sync MedlinePlus (only changed docs re-embedded)
docker compose run --rm jobs eval retrieval    # retrieval ablation → reports/
docker compose run --rm jobs eval safety       # safety/triage suite
docker compose run --rm jobs ask "What is HbA1c?" --trace
```

## Development

```bash
uv sync                       # Python 3.12 environment from uv.lock
uv run pytest -q              # unit tests (no services needed)
uv run ruff check src tests ui && uv run ruff format --check src tests ui
```

## Data, licensing and attribution

- **MedlinePlus** health-topic summaries and MedlinePlus Genetics summaries are U.S. government works
  in the public domain. Source: MedlinePlus, National Library of Medicine. Copyrighted material
  linked from MedlinePlus (A.D.A.M. Medical Encyclopedia, AHFS drug monographs, Natural Medicines
  herb monographs, external sites) is deliberately **not** ingested. MedRAG is not affiliated with or
  endorsed by NLM.
- **MedQuAD** (Ben Abacha & Demner-Fushman, 2019), CC BY 4.0, is used for evaluation only.
  Only its collections drawn from the same sources as the corpus (MedlinePlus health topics,
  Genetics Home Reference) are used, so every question has a gold page in the index.

## Known limitations

- The corpus has short summaries (~2.8k characters per topic), not full articles: many specific
  questions (drug doses, statistics) are correctly answered with "not enough evidence".
- On a CPU-only host a 4B model takes roughly 20–60 s per answer; streaming responses are planned.
- The UI is served over plain HTTP behind a shared password; HTTPS needs a domain (planned).
